//! A project that has used this computer's machine, opened from another place: a copy of its folder is a backup of it.
use super::*;

/// One computer: a Calcifer with its own home, and its machine.
fn computer(at: &FsPath) -> Arc<Api> {
    std::fs::create_dir_all(at).unwrap();
    let at = platform::durable::canonical(at).unwrap();
    let home = platform::paths::Home::under(&at.join("cozy-home"));
    home.open().unwrap();
    let mut config = ::api::config::Config { hub_url: ::api::config::Origin::parse("http://127.0.0.1:9").unwrap(), ..Default::default() };
    config.machine.root = Some(at.join("engine"));
    config.machine.store = Some(at.join("tensorfs"));
    config.machine.visible_devices = Some(String::new());
    let calcifer = crate::Calcifer::open(&home.calcifer()).unwrap();
    bind_calcifer(&home.calcifer()).unwrap();
    let machines = crate::machines::Machines::start(calcifer.clone(), home, &at, &config);
    Api::new(calcifer, machines, "copied-project-test")
}

async fn off(api: &Arc<Api>) {
    assert!(api.machines.local_stopped_if(api.machines.local.host_generation()).await);
    api.machines.close();
    api.calcifer.close();
}

fn project(at: &FsPath, id: &str) -> PathBuf {
    std::fs::create_dir_all(at).unwrap();
    let at = platform::durable::canonical(at).unwrap();
    let file = at.join(db::DB);
    db::create(&file, &db::Stored { written: written::Written::default().into(), ..Default::default() }, &[], &[]).unwrap();
    let mut conn = db::open(&file).unwrap();
    db::set_identity(&mut conn, &file, id, "film", None).unwrap();
    at
}

fn copy(from: &FsPath, to: &FsPath) -> PathBuf {
    std::fs::create_dir_all(to.parent().unwrap()).unwrap();
    // Held open, or closing the database elsewhere empties its log under `cp`.
    let open = db::open(&from.join(db::DB)).unwrap();
    open.query_row("SELECT count(*) FROM meta", [], |row| row.get::<_, i64>(0)).unwrap();
    assert!(std::process::Command::new("cp").arg("-a").args([from, to]).status().unwrap().success());
    platform::durable::canonical(to).unwrap()
}

/// A copy made while the project was open has a log. One made over it once the project is closed has the newer project, whole.
#[test]
fn a_copy_over_an_earlier_one_has_the_newer_project() {
    let home = tempfile::tempdir().unwrap();
    let root = project(&home.path().join("film"), "copied-twice");
    let records = |at: &FsPath| at.join("records.sqlite3");
    let open = |at: &FsPath| [db::open(&at.join(db::DB)).unwrap(), platform::durable::sealed::open(&records(at), rusqlite::OpenFlags::default(), std::time::Duration::ZERO).unwrap()];
    let over = || assert!(std::process::Command::new("cp").arg("-a").args([&root, &home.path().join("backup")]).status().unwrap().success());
    std::fs::create_dir(home.path().join("backup")).unwrap();
    let edit = |to: &[rusqlite::Connection; 2], said: &str| for conn in to { conn.execute_batch(&format!("INSERT INTO edits VALUES ('{said}')")).unwrap(); };
    let conns = open(&root);
    conns[1].execute_batch("PRAGMA journal_mode = WAL").unwrap();
    for conn in &conns { conn.execute_batch("CREATE TABLE edits (said TEXT)").unwrap(); }
    edit(&conns, "early");
    over();
    for _ in 0..300 { edit(&conns, "late"); }
    drop(conns);
    // Opened and closed once more, it still has something to put in the log's place.
    for conn in open(&root) { conn.query_row("SELECT COUNT(*) FROM edits", [], |row| row.get::<_, i64>(0)).unwrap(); }
    over();
    for conn in open(&home.path().join("backup/film")) {
        let late: i64 = conn.query_row("SELECT COUNT(*) FROM edits WHERE said = 'late'", [], |row| row.get(0)).unwrap();
        assert_eq!(late, 300, "{:?}", conn.path());
    }
    for database in [root.join(db::DB), records(&root)] {
        let beside = |end: &str| std::fs::metadata(format!("{}{end}", database.display())).ok().map(|file| file.len());
        assert_eq!((beside("-wal"), beside("-shm")), (Some(0), None), "{database:?}");
    }
}

/// The project opened, and its files' place on this computer's machine, as a run of it is sent there.
async fn working(api: &Arc<Api>, root: &FsPath) -> Result<(String, crate::link::Link), Error> {
    let id = api.projects.open(api, root)?.id.clone();
    api.machines.local_up().await?;
    let link = api.calcifer.link("local").unwrap().expect("this computer's machine");
    let placed = crate::placement::verify_project_machine(api.calcifer.store(), &id, root, "local")?;
    Ok((id.clone(), crate::private_io::execution_link(&id, root, &placed, &link).await?))
}

async fn put(link: &crate::link::Link, said: &str) {
    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(&file, said).unwrap();
    link.write_many(vec![(::api::ids::Digest::of(said.as_bytes()), said.len() as u64, file.path().to_owned())], false).await.unwrap();
}

async fn holds(link: &crate::link::Link, said: &str) -> bool {
    link.held(&::api::ids::Digest::of(said.as_bytes()), said.len() as u64).await.unwrap() == said.len() as u64
}

/// A run of the project recorded for this computer's machine, not sent yet.
async fn asked(api: &Arc<Api>, root: &FsPath) -> crate::RunId {
    // Recorded by itself a moment after Cozy starts, or by the first run named for it.
    api.machines.reach("local").await.unwrap();
    asked_of(api, root, ::api::calcifer::Kind::Call)
}

fn asked_of(api: &Arc<Api>, root: &FsPath, kind: ::api::calcifer::Kind) -> crate::RunId {
    let project = api.projects.open(api, root).unwrap();
    let store = RunOwner::of(&project, &api.calcifer).store().unwrap();
    let mut bytes = [0u8; 12];
    getrandom::fill(&mut bytes).unwrap();
    let id = crate::RunId::mint(bytes);
    let run = crate::store::NewRun {
        project: Some(project.id.clone()),
        id: id.clone(),
        kind,
        target: "test/op".into(),
        hub: None,
        machine: (kind == ::api::calcifer::Kind::Call).then(|| "local".into()),
        pinned: true,
        spec: ::api::machine::RunSpec::default(),
        out_dir: landing(root),
        warnings: vec![],
        inputs: vec![],
        wants: None,
        agreed: None,
        stays: vec![],
        batch: String::new(),
        job: None,
        task: crate::store::Task::None,
    };
    store.submit(id.as_str(), "digest", run).unwrap();
    id
}

/// How run `id` stands in the project: its state, and why it ended.
fn stands(api: &Arc<Api>, root: &FsPath, id: &crate::RunId) -> (crate::store::State, Option<String>) {
    let project = api.projects.open(api, root).unwrap();
    let row = RunOwner::of(&project, &api.calcifer).store().unwrap().run(id.as_str()).unwrap().unwrap();
    (row.state, row.reason.map(|reason| reason.code.to_string()))
}

const FIXTURE: &str = "COZY_COPIED_PROJECT_FIXTURE";

/// `other` as one more computer, in a process of its own: it opens `film` in it and works on it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn another_computer_fixture() {
    let Some(at) = std::env::var_os(FIXTURE).map(PathBuf::from) else { return };
    let api = computer(&at);
    let root = platform::durable::canonical(&at.join("film")).unwrap();
    let (id, link) = working(&api, &root).await.unwrap();
    assert_eq!(id, "copied-elsewhere", "a backup is the same project");
    let going = std::fs::read_to_string(at.join("going")).unwrap().try_into().unwrap();
    assert_eq!(stands(&api, &root, &going), (crate::store::State::Settled, Some("project_copied".into())));
    drop(api.projects.store(&api, &id).await.unwrap());
    let mine = asked(&api, &root).await;
    assert_eq!(stands(&api, &root, &mine).0, crate::store::State::Queued);
    put(&link, "made on the other computer").await;
    assert!(holds(&link, "made on the other computer").await);
    off(&api).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_copy_on_another_computer_opens_and_works() {
    let temp = tempfile::tempdir().unwrap();
    let root = project(&temp.path().join("one/film"), "copied-elsewhere");
    let api = computer(&temp.path().join("one"));
    let (_, link) = working(&api, &root).await.unwrap();
    put(&link, "made before the copy").await;
    let going = asked(&api, &root).await;
    let other = temp.path().join("two");
    copy(&root, &other.join("film"));
    std::fs::write(other.join("going"), going.as_str()).unwrap();

    let done = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "project::copied_tests::another_computer_fixture", "--nocapture"]).env(FIXTURE, &other).env("HOME", &other).output().unwrap();
    assert!(done.status.success(), "{}{}", String::from_utf8_lossy(&done.stdout), String::from_utf8_lossy(&done.stderr));

    // The original goes on as it was.
    assert_eq!(stands(&api, &root, &going), (crate::store::State::Queued, None));
    let (_, link) = working(&api, &root).await.unwrap();
    assert!(holds(&link, "made before the copy").await && !holds(&link, "made on the other computer").await);
    off(&api).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_project_moved_by_hand_opens_and_works() {
    let temp = tempfile::tempdir().unwrap();
    let root = project(&temp.path().join("film"), "moved-by-hand");
    let api = computer(temp.path());
    let (_, link) = working(&api, &root).await.unwrap();
    put(&link, "made before the move").await;

    let moved = root.with_file_name("elsewhere");
    std::fs::rename(&root, &moved).unwrap();
    let (id, link) = working(&api, &moved).await.unwrap();
    assert_eq!(id, "moved-by-hand");
    assert!(holds(&link, "made before the move").await);
    put(&link, "made after the move").await;
    assert!(!root.exists(), "nothing is written where it was");
    off(&api).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_copy_beside_its_open_original_works_apart_from_it() {
    let temp = tempfile::tempdir().unwrap();
    let root = project(&temp.path().join("film"), "copied-beside");
    let api = computer(temp.path());
    let (id, link) = working(&api, &root).await.unwrap();
    let _open = api.projects.open(&api, &root).unwrap();
    put(&link, "made before the copy").await;
    let going = asked(&api, &root).await;

    let beside = copy(&root, &temp.path().join("film copy"));
    let (own, theirs) = working(&api, &beside).await.unwrap();
    assert_ne!(own, id);
    assert_eq!(stands(&api, &beside, &going), (crate::store::State::Settled, Some("project_copied".into())));
    assert_eq!(stands(&api, &root, &going), (crate::store::State::Queued, None));
    put(&theirs, "made in the copy").await;
    let (again, link) = working(&api, &root).await.unwrap();
    assert_eq!(again, id);
    put(&link, "made in the original").await;
    assert!(holds(&link, "made in the original").await && !holds(&link, "made in the copy").await);
    assert!(holds(&theirs, "made in the copy").await && !holds(&theirs, "made in the original").await);
    off(&api).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_project_put_back_from_its_copy_works() {
    let temp = tempfile::tempdir().unwrap();
    let root = project(&temp.path().join("film"), "put-back");
    let api = computer(temp.path());
    let (_, link) = working(&api, &root).await.unwrap();
    put(&link, "made before the copy").await;
    let backup = copy(&root, &temp.path().join("backups/film"));
    put(&link, "made after the copy").await;

    std::fs::remove_dir_all(&root).unwrap();
    copy(&backup, &root);
    let (id, link) = working(&api, &root).await.unwrap();
    assert_eq!(id, "put-back");
    assert!(holds(&link, "made before the copy").await && !holds(&link, "made after the copy").await);
    put(&link, "made again").await;
    assert!(holds(&link, "made again").await);
    off(&api).await;
}

/// What a copy's own render owes goes on after Cozy restarts, beside runs that came with the copy.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_copy_resumes_its_own_render() {
    let temp = tempfile::tempdir().unwrap();
    let root = project(&temp.path().join("film"), "resumed-copy");
    let api = computer(temp.path());
    api.projects.open(&api, &root).unwrap();
    asked(&api, &root).await;
    let beside = copy(&root, &temp.path().join("film copy"));
    let id = {
        let project = api.projects.open(&api, &beside).unwrap();
        project.folder.update_walk(|walk| walk.walk.asks.push(Ask { id: "mine".into(), ..Default::default() })).unwrap();
        project.id.clone()
    };
    drop(api.projects.store(&api, &id).await.unwrap());
    let project = api.projects.open(&api, &beside).unwrap();
    let began = Instant::now();
    while !project.folder.walk_now().unwrap().walk.asks.is_empty() {
        assert!(began.elapsed().as_secs() < 20, "its render wasn't taken up");
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    off(&api).await;
}

/// A project moved by hand while a run of it goes is left where it was: the run lands there.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_project_moved_while_it_runs_is_put_back() {
    let temp = tempfile::tempdir().unwrap();
    let root = project(&temp.path().join("film"), "moved-running");
    let api = computer(temp.path());
    let (_, link) = working(&api, &root).await.unwrap();
    put(&link, "made before the move").await;
    let _open = api.projects.open(&api, &root).unwrap();
    asked_of(&api, &root, ::api::calcifer::Kind::Here);
    api.calcifer.attach_project(&RunOwner::of(&_open, &api.calcifer).store().unwrap()).unwrap();

    let moved = root.with_file_name("elsewhere");
    std::fs::rename(&root, &moved).unwrap();
    let refused = working(&api, &moved).await.map(drop).unwrap_err();
    assert_eq!(refused.code, "project_busy");
    std::fs::rename(&moved, &root).unwrap();
    // Nothing of it changed meanwhile: what is running reads and writes there at once.
    assert!(holds(&link, "made before the move").await);
    off(&api).await;
}

const KILLED: &str = "COZY_KILLED_CALCIFER_FIXTURE";

/// `a_run_waits_for_a_project_held_as_it_opens`, up to the kill: its machine has had something of the project.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_killed_calcifer_fixture() {
    let Some(at) = std::env::var_os(KILLED).map(PathBuf::from) else { return };
    let api = computer(&at);
    working(&api, &platform::durable::canonical(&at.join("film")).unwrap()).await.unwrap();
    std::process::exit(0);
}

/// A kill left a run of a project on its machine, and another program is writing to the project's records as the next machine opens them: a
/// run of the project waits and says why, and goes on once that program is done (cl-1518).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_run_waits_for_a_project_held_as_it_opens() {
    let temp = tempfile::tempdir().unwrap();
    let root = project(&temp.path().join("film"), "held-opening");
    let done = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "project::copied_tests::a_killed_calcifer_fixture", "--nocapture"]).env(KILLED, temp.path()).env("HOME", temp.path()).output().unwrap();
    assert!(done.status.success(), "{}{}", String::from_utf8_lossy(&done.stdout), String::from_utf8_lossy(&done.stderr));
    let marker: Value = serde_json::from_slice(&std::fs::read(root.join(::api::machine::LOCAL_PRIVATE_MARKER)).unwrap()).unwrap();
    let left = json!({"local_private": marker["storage"]}).to_string();
    let runs = temp.path().join("engine/var/lib/cozy/engine/execution/executions.sqlite3");
    let runs = rusqlite::Connection::open_with_flags(runs, rusqlite::OpenFlags::SQLITE_OPEN_READ_WRITE).unwrap();
    runs.execute("INSERT INTO executions(idempotency_key,invocation,record,state,updated_ms) VALUES ('left',?1,'{}','running',0)", [left]).unwrap();
    let other = rusqlite::Connection::open(root.join(".vault-machine/objects.sqlite3")).unwrap();
    other.execute_batch("BEGIN IMMEDIATE").unwrap();

    let api = computer(temp.path());
    let open = api.projects.open(&api, &root).unwrap();
    let id = asked(&api, &root).await;
    api.calcifer.attach_project(&RunOwner::of(&open, &api.calcifer).store().unwrap()).unwrap();
    let waits = || crate::lock(&api.calcifer.live).get(&id).and_then(|live| live.waiting.clone());
    let until = async |there: &dyn Fn() -> bool| {
        let began = Instant::now();
        while !there() {
            assert!(began.elapsed().as_secs() < 30, "{:?}, it waits for {:?}", stands(&api, &root, &id), waits());
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
    };
    until(&|| waits().is_some_and(|why| why.contains("objects.sqlite3 is open in another program"))).await;
    assert_eq!(stands(&api, &root, &id), (crate::store::State::Queued, None));
    // How the run that was left ends is the engine's to test.
    runs.execute("DELETE FROM executions WHERE idempotency_key='left'", []).unwrap();
    other.execute_batch("ROLLBACK").unwrap();
    until(&|| stands(&api, &root, &id).0 == crate::store::State::Settled).await;
    // Its machine had it: it names no package.
    assert_eq!(stands(&api, &root, &id).1.as_deref(), Some("invalid_source"));
    off(&api).await;
}

/// Moved while its board renders, it's refused in its new place, and asking for it by its id, code or name doesn't say to open it there.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_project_moved_while_it_renders_says_how_to_open_it() {
    let temp = tempfile::tempdir().unwrap();
    let root = project(&temp.path().join("film"), "moved-rendering");
    let api = computer(temp.path());
    let open = api.projects.open(&api, &root).unwrap();
    *open.walking.lock().unwrap() = true;
    let moved = root.with_file_name("elsewhere");
    std::fs::rename(&root, &moved).unwrap();
    let refused = api.projects.open(&api, &moved).map(drop).unwrap_err();
    assert_eq!((refused.code.as_str(), refused.next.as_slice()), ("project_busy", ["cozy restart".to_owned()].as_slice()));
    assert_eq!(refused.message, format!("film was moved out of {} while it had runs going.", root.display()));
    for named in [&open.id, &open.code, "film"] {
        let asked = known(&api, named).map(drop).unwrap_err();
        assert_eq!((&asked.code, &asked.message), (&refused.code, &refused.message), "{named}");
    }
    *open.walking.lock().unwrap() = false;
    assert_eq!(known(&api, &open.id).map(drop).unwrap_err().code, "project_unknown");
    assert_eq!(api.projects.open(&api, &moved).unwrap().id, "moved-rendering");
    off(&api).await;
}

/// A folder that leads to a project by a second path isn't a copy of it: its id stays, and its runs go on.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_project_reached_by_another_path_is_the_same_one() {
    let temp = tempfile::tempdir().unwrap();
    let root = project(&temp.path().join("film"), "two-paths");
    let api = computer(temp.path());
    working(&api, &root).await.unwrap();
    let open = api.projects.open(&api, &root).unwrap();
    let going = asked_of(&api, &root, ::api::calcifer::Kind::Here);
    api.calcifer.attach_project(&RunOwner::of(&open, &api.calcifer).store().unwrap()).unwrap();

    let moved = root.with_file_name("elsewhere");
    std::fs::rename(&root, &moved).unwrap();
    std::os::unix::fs::symlink(&moved, &root).unwrap();
    assert_eq!(api.projects.open(&api, &moved).map(drop).unwrap_err().code, "project_busy");
    api.calcifer.retire_project(&open.id);
    drop(open);
    assert_eq!(api.projects.open(&api, &moved).unwrap().id, "two-paths");
    assert_ne!(stands(&api, &moved, &going).0, crate::store::State::Settled);
    off(&api).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_copy_is_renamed_before_its_first_run() {
    let temp = tempfile::tempdir().unwrap();
    let root = project(&temp.path().join("film"), "renamed-copy");
    let api = computer(temp.path());
    let (_, link) = working(&api, &root).await.unwrap();
    put(&link, "made before the copy").await;
    let beside = copy(&root, &temp.path().join("film copy"));
    let id = api.projects.open(&api, &beside).unwrap().id.clone();

    let named = beside.with_file_name("second cut");
    tokio::task::block_in_place(|| vault::relocate(&api, &beside, &vault::Relocation::Rename(named.clone()))).unwrap();
    let (own, theirs) = working(&api, &named).await.unwrap();
    assert_eq!(own, id);
    put(&theirs, "made in the copy").await;
    assert!(holds(&link, "made before the copy").await && !holds(&link, "made in the copy").await);
    off(&api).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_copy_opened_many_times_at_once_gets_one_id() {
    let temp = tempfile::tempdir().unwrap();
    let root = project(&temp.path().join("film"), "opened-at-once");
    let api = computer(temp.path());
    api.projects.open(&api, &root).unwrap();
    for round in 0..10 {
        let beside = copy(&root, &temp.path().join(format!("copy {round}")));
        let ready = std::sync::Barrier::new(4);
        let ids: HashSet<String> = tokio::task::block_in_place(|| std::thread::scope(|scope| {
            let runtime = tokio::runtime::Handle::current();
            let asking: Vec<_> = (0..4).map(|each| {
                let (api, beside, ready, runtime) = (&api, &beside, &ready, runtime.clone());
                scope.spawn(move || {
                    let _runtime = runtime.enter();
                    ready.wait();
                    match each % 2 {
                        0 => api.projects.open(api, beside).unwrap().id.clone(),
                        _ => identify(api, beside).unwrap().id,
                    }
                })
            }).collect();
            asking.into_iter().map(|asked| asked.join().unwrap()).collect()
        }));
        assert_eq!(ids.len(), 1, "round {round}: {ids:?}");
        assert!(!ids.contains("opened-at-once"));
    }
    off(&api).await;
}

/// A run an earlier build left going says whose it is once its project opens, so a copy made from then on ends it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_run_from_an_earlier_build_says_whose_it_is() {
    let temp = tempfile::tempdir().unwrap();
    let root = project(&temp.path().join("film"), "earlier-build");
    let api = computer(temp.path());
    let going = asked(&api, &root).await;
    let whose = |conn: &rusqlite::Connection| db::meta(conn, "runs_calcifer");
    let conn = db::open(&root.join(db::DB)).unwrap();
    let mine = whose(&conn).unwrap();
    conn.execute("DELETE FROM meta WHERE key = 'runs_calcifer'", []).unwrap();
    assert_eq!(stands(&api, &root, &going), (crate::store::State::Queued, None));
    assert_eq!(whose(&conn), Some(mine));
    off(&api).await;
}

/// Its id is made anew only where it has none: a new one ends every run still going.
#[test]
fn a_calcifer_id_that_can_t_be_read_is_left_alone() {
    let temp = tempfile::tempdir().unwrap();
    let id = temp.path().join("id");
    std::fs::write(&id, b"\xff\xfe").unwrap();
    assert_eq!(bind_calcifer(temp.path()).unwrap_err().code, "calcifer_id");
    assert_eq!(std::fs::read(&id).unwrap(), b"\xff\xfe");
}

/// cl-1585: `cozy` asks whose folder a file is in, also of a backup, a broken project and a locked one: that opens and changes none.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn asking_whether_a_folder_is_encrypted_leaves_a_backup_alone() {
    let home = tempfile::tempdir().unwrap();
    let base = platform::durable::canonical(home.path()).unwrap();
    let api = computer(&base.join("computer"));
    let root = project(&base.join("film"), "film-original");
    api.projects.open(&api, &root).unwrap();
    let backup = copy(&root, &base.join("backups/film"));
    for folder in ["backups/film/files", "broken/pictures", "locked/pictures", "nobodys"] {
        std::fs::create_dir_all(base.join(folder)).unwrap();
    }
    std::fs::write(base.join("broken").join(db::DB), "another program's file").unwrap();
    std::fs::write(base.join("locked").join(project_vault::KEYBAG_FILE), "{}").unwrap();
    let before = (kept_identity(&backup), api.calcifer.store().project_roots().unwrap());
    let listen = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let at = format!("http://{}/v1/projects", listen.local_addr().unwrap());
    let served = routes(&api).with_state(api.clone());
    let serving = tokio::spawn(async move { axum::serve(listen, served).await.unwrap() });
    for (folder, encrypted) in [("backups/film/files", Some(false)), ("broken/pictures", Some(false)), ("locked/pictures", Some(true)), ("nobodys", None)] {
        let url = format!("{at}/{}/vault", base.join(folder).to_str().unwrap().replace('/', "%2F"));
        let answer: Value = reqwest::Client::new().get(&url).send().await.unwrap().json().await.unwrap();
        assert_eq!(answer["encrypted"].as_bool(), encrypted, "{folder}: {answer}");
    }
    assert_eq!((kept_identity(&backup), api.calcifer.store().project_roots().unwrap()), before);
    serving.abort();
    off(&api).await;
}
