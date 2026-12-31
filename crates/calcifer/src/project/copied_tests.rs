//! A project that has used this computer's machine, opened from another place: a copy of its folder is a backup of it.
use super::*;

/// One computer: a Calcifer with its own home, and its machine.
pub(super) fn computer(at: &FsPath) -> Arc<Api> {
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

pub(super) async fn off(api: &Arc<Api>) {
    // Its machine may start or stop by itself between the question which one it is and the stop's turn: then it's asked again.
    loop {
        let start = api.machines.local.start.lock().unwrap().clone();
        if let Some(start) = start {
            let _ = start.await;
        }
        if api.machines.local_stopped_if(api.machines.local.host_generation()).await {
            break;
        }
    }
    api.machines.close();
    api.calcifer.close();
}

pub(super) fn project(at: &FsPath, id: &str) -> PathBuf {
    std::fs::create_dir_all(at).unwrap();
    let at = platform::durable::canonical(at).unwrap();
    let file = at.join(db::DB);
    db::create(&file, &db::Stored { written: written::Written::default().into(), ..Default::default() }, &[], &[]).unwrap();
    let mut conn = db::open(&file).unwrap();
    db::set_identity(&mut conn, &file, id, "film", None).unwrap();
    at
}

pub(super) fn copy(from: &FsPath, to: &FsPath) -> PathBuf {
    std::fs::create_dir_all(to.parent().unwrap()).unwrap();
    // Held open, or closing the database elsewhere empties its log under `cp`.
    let open = db::open(&from.join(db::DB)).unwrap();
    open.query_row("SELECT count(*) FROM meta", [], |row| row.get::<_, i64>(0)).unwrap();
    assert!(std::process::Command::new("cp").arg("-a").args([from, to]).status().unwrap().success());
    platform::durable::canonical(to).unwrap()
}

/// A backup is opened while the project's drive is away, or while the project can't be read. It waits: opened as the project it would take
/// its place, and as a copy it would lose its id, which only the project's own folder can tell.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_copy_waits_until_its_original_can_be_read() {
    let home = tempfile::tempdir().unwrap();
    let api = computer(home.path());
    let base = platform::durable::canonical(home.path()).unwrap();
    let (drive, aside) = (base.join("drive"), base.join("aside"));
    let id = "project-on-a-drive";
    let root = project(&drive.join("film"), id);
    let opens = |at: &FsPath| api.projects.open(&api, at).map(|project| {
        let is = (project.id.clone(), project.code.clone(), project.key(), db::store_secret(&db::connect(&at.join(db::DB), true).unwrap(), &project.id).unwrap().unwrap());
        stop(&api, &project).unwrap();
        is
    }).map_err(|error| (error.code.clone(), error.message.contains(&*root.to_string_lossy())));
    let was = opens(&root).unwrap();
    let backup = copy(&root, &base.join("backup/film"));
    let held = || std::fs::read(backup.join(db::DB)).unwrap();
    let (before, waits) = (held(), Err(("project_copy".to_owned(), true)));

    // Without its drive an empty folder is there.
    let unmount = || { std::fs::rename(&drive, &aside).unwrap(); std::fs::create_dir(&drive).unwrap(); };
    let mount = || { std::fs::remove_dir(&drive).unwrap(); std::fs::rename(&aside, &drive).unwrap(); };
    for listed in [false, true] {
        unmount();
        if listed { assert!(indexed(&api).unwrap().iter().any(|entry| entry.id == id && entry.away)); }
        assert_eq!(opens(&backup), waits);
        mount();
        assert_eq!(opens(&root).unwrap(), was);
    }
    // It's there, and its database can't be read.
    std::fs::rename(root.join(db::DB), base.join("whole.db")).unwrap();
    std::fs::write(root.join(db::DB), "damaged").unwrap();
    assert_eq!(opens(&backup), waits);
    assert!(held() == before, "nothing of the backup changed");
    std::fs::rename(base.join("whole.db"), root.join(db::DB)).unwrap();

    // Its drive is somewhere else now: it's the project itself, as long as the drive tells when a folder was made.
    if std::fs::metadata(&root).unwrap().created().is_ok() {
        unmount();
        assert_eq!(opens(&aside.join("film")).unwrap(), was);
        mount();
    }
    assert_eq!(opens(&root).unwrap(), was);

    // It's there with this id, though it couldn't be read as the backup was compared with it.
    assert_eq!(sure_of_original(&api, id, &backup).unwrap_err().code, "project_copy");

    // Beside it, the backup is a project of its own, with a secret of its own.
    let beside = copy(&root, &base.join("beside"));
    let other = opens(&beside).unwrap();
    assert!(other.0 != was.0 && other.1 != was.1 && other.2 != was.2 && other.3 != was.3);
    // Off the list, or deleted, the project goes on in its backup.
    unmount();
    unlist(State(api.clone()), Path(id.to_owned())).await.map(drop).map_err(|refused| refused.0).unwrap();
    assert_eq!(opens(&backup).unwrap(), was);
    off(&api).await;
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
    Ok((id.clone(), crate::private_io::execution_link(&Located::named(&id, root), &placed, &link).await?))
}

async fn sent(link: &crate::link::Link, said: &str) -> Result<(), crate::link::LinkError> {
    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(&file, said).unwrap();
    link.write_many(vec![(::api::ids::Digest::of(said.as_bytes()), said.len() as u64, file.path().to_owned())], false).await.map(drop)
}

async fn put(link: &crate::link::Link, said: &str) {
    sent(link, said).await.unwrap();
}

async fn holds(link: &crate::link::Link, said: &str) -> bool {
    link.held(&::api::ids::Digest::of(said.as_bytes()), said.len() as u64).await.unwrap() == said.len() as u64
}

/// A run of the project recorded for this computer's machine, not sent yet.
async fn asked(api: &Arc<Api>, root: &FsPath) -> crate::RunId {
    // Recorded by itself a moment after Cozy starts, or by the first run named for it.
    api.machines.reach("local").await.unwrap();
    asked_of(api, root, Some("local"))
}

/// A run of the project recorded for `machine`, or waiting for one.
pub(super) fn asked_of(api: &Arc<Api>, root: &FsPath, machine: Option<&str>) -> crate::RunId {
    asked_as(api, root, machine, None, vec![])
}

/// The same under `key`, which says whether it's a take's, with `inputs` for its machine.
pub(super) fn asked_as(api: &Arc<Api>, root: &FsPath, machine: Option<&str>, key: Option<&str>, inputs: Vec<(::api::ids::Digest, u64)>) -> crate::RunId {
    let project = api.projects.open(api, root).unwrap();
    let store = RunOwner::of(&project, &api.calcifer).store().unwrap();
    let mut bytes = [0u8; 12];
    getrandom::fill(&mut bytes).unwrap();
    let id = crate::RunId::mint(bytes);
    let run = crate::store::NewRun {
        project: Some(project.id.clone()),
        id: id.clone(),
        kind: ::api::calcifer::Kind::Call,
        target: "test/op".into(),
        hub: None,
        machine: machine.map(str::to_owned),
        pinned: machine.is_some(),
        spec: ::api::machine::RunSpec::default(),
        out_dir: landing(root),
        warnings: vec![],
        inputs,
        wants: None,
        agreed: None,
        stays: vec![],
        batch: String::new(),
        job: None,
        task: crate::store::Task::None,
    };
    store.submit(key.unwrap_or(id.as_str()), "digest", run).unwrap();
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
    let marker = || std::fs::read(root.join(::api::machine::LOCAL_PRIVATE_MARKER)).unwrap();
    let before = marker();

    let done = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "project::copied_tests::another_computer_fixture", "--nocapture"]).env(FIXTURE, &other).env("HOME", &other).output().unwrap();
    assert!(done.status.success(), "{}{}", String::from_utf8_lossy(&done.stdout), String::from_utf8_lossy(&done.stderr));

    // The original goes on as it was.
    assert_eq!(marker(), before);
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
    // Refused until its store has closed in the old place, as a client is, which asks again.
    let began = Instant::now();
    while let Err(refused) = sent(&link, "made after the move").await {
        assert!(matches!(refused, crate::link::LinkError::Held(_)) && began.elapsed().as_secs() < 30, "{refused:?}");
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    assert!(holds(&link, "made before the move").await);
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

/// Each write's answer names the project's revision that has it, and what's read then is at that. One given again names the newest. Put back from
/// an older copy, the project goes on above all it said before, or a page would take what it says now for older (cl-1704).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_projects_revision_never_goes_down() {
    let temp = tempfile::tempdir().unwrap();
    let root = project(&temp.path().join("film"), "revised");
    let api = computer(temp.path());
    api.projects.open(&api, &root).unwrap();
    let listen = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let at = format!("http://{}/v1/projects/revised", listen.local_addr().unwrap());
    let routes = super::routes(&api).with_state(api.clone());
    let server = tokio::spawn(async move { axum::serve(listen, routes).await.unwrap() });
    let http = reqwest::Client::new();
    let write = async |method: reqwest::Method, path: &str, key: &str, body: serde_json::Value| {
        let said = http.request(method, format!("{at}/{path}")).header("idempotency-key", key).json(&body).send().await.unwrap();
        let revision = said.headers()["cozy-revision"].to_str().unwrap().parse::<u64>().unwrap();
        (said.status().as_u16(), revision, said.text().await.unwrap())
    };
    let seq = async || http.get(&at).send().await.unwrap().json::<serde_json::Value>().await.unwrap()["seq"].as_u64().unwrap();
    let says = |words: &str| serde_json::json!({"fields": {"text": words}});

    let (status, made, said) = write(reqwest::Method::POST, "assets", "one", serde_json::json!({"name": "note", "exact": true, "kind": "text", "fields": {"text": "a"}})).await;
    assert!((200..300).contains(&status), "{status}: {said}");
    assert_eq!(seq().await, made);
    let backup = copy(&root, &temp.path().join("backups/film"));
    let (_, first, once) = write(reqwest::Method::PATCH, "assets/note", "two", says("b")).await;
    let (_, second, _) = write(reqwest::Method::PATCH, "assets/note", "three", says("c")).await;
    assert!(made < first && first < second, "{made} {first} {second}");
    let read = http.post(format!("{at}/read")).json(&serde_json::json!({"names": ["note"]})).send().await.unwrap().json::<serde_json::Value>().await.unwrap();
    assert_eq!((&read["seq"], &read["found"][0]["fields"]["text"]), (&second.into(), &"c".into()));
    assert_eq!(write(reqwest::Method::PATCH, "assets/note", "two", says("b")).await, (200, second, once));
    assert_eq!(write(reqwest::Method::PATCH, "assets/nothing", "four", says("d")).await.1, second);

    std::fs::remove_dir_all(&root).unwrap();
    copy(&backup, &root);
    api.projects.open(&api, &root).unwrap();
    let back = seq().await;
    assert!(back > second, "{back} after {second}");
    assert!(write(reqwest::Method::PATCH, "assets/note", "five", says("e")).await.1 > back);
    server.abort();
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

/// A project of this computer's at work: a render of it is owed as its walk goes, and a run waits its turn to be sent, which the answered
/// guard holds. The run too.
async fn at_work_in(api: &Arc<Api>, open: &Arc<Project>) -> (tokio::sync::OwnedMutexGuard<()>, crate::RunId) {
    let turn = api.calcifer.machine("local").unwrap().3.lock_owned().await;
    let going = asked(api, &open.root).await;
    *open.walking.lock().unwrap() = true;
    open.folder.update_walk(|walk| walk.walk.asks.push(Ask { id: "owed".into(), ..Default::default() })).unwrap();
    api.calcifer.attach_project(&RunOwner::of(open, &api.calcifer).store().unwrap()).unwrap();
    until(|| crate::lock(&api.calcifer.driving).contains_key(&going)).await;
    (turn, going)
}

fn waits(api: &Arc<Api>, id: &crate::RunId) -> Option<String> {
    crate::lock(&api.calcifer.live).get(id).and_then(|live| live.waiting.clone())
}

/// Run `id`'s driver begins: it has seen the project's folder where it is, and waits for its turn there until what this returns is dropped.
#[cfg(any(target_os = "linux", target_os = "macos"))]
async fn late(api: &Arc<Api>, root: &FsPath, id: &crate::RunId) -> vault::ProjectTransition {
    let gate = (0..).find_map(|_| { std::thread::yield_now(); vault::try_transition(root) }).unwrap();
    api.calcifer.drive(id.clone());
    until(|| crate::lock(&api.calcifer.driving).contains_key(id)).await;
    tokio::time::sleep(std::time::Duration::from_millis(300)).await;
    gate
}

#[track_caller]
pub(super) fn until(there: impl Fn() -> bool) -> impl Future<Output = ()> {
    let (began, asked) = (Instant::now(), std::panic::Location::caller());
    async move {
        while !there() {
            assert!(began.elapsed().as_secs() < 30, "it never came: {asked}");
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
    }
}

/// The run and the render go on in `root`, though nothing but `open` asked for the project there.
async fn goes_on_in(api: &Arc<Api>, root: &FsPath, (turn, going): (tokio::sync::OwnedMutexGuard<()>, crate::RunId)) {
    assert_eq!(stands(api, root, &going), (crate::store::State::Queued, None));
    drop(turn);
    until(|| stands(api, root, &going).0 == crate::store::State::Settled).await;
    // Its machine had it: it names no package.
    assert_eq!(stands(api, root, &going).1.as_deref(), Some("invalid_source"));
    let open = api.projects.open(api, root).unwrap();
    until(|| open.folder.walk_now().unwrap().walk.asks.is_empty()).await;
}

/// Moved by hand while it works, and back again while it's open there: what goes on is taken up where it is now, whether or not
/// something looked at every project meanwhile and let it go.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_project_moved_while_it_works_goes_on_where_it_is() {
    for looked in [false, true] {
        let temp = tempfile::tempdir().unwrap();
        let id = format!("moved-working-{looked}");
        let root = project(&temp.path().join("film"), &id);
        let api = computer(temp.path());
        working(&api, &root).await.unwrap();
        let moved = root.with_file_name("elsewhere");
        for (from, to) in [(&root, &moved), (&moved, &root)] {
            let was = api.projects.open(&api, from).unwrap();
            let work = at_work_in(&api, &was).await;
            std::fs::rename(from, to).unwrap();
            if looked { api.calcifer.at_rest(0).unwrap(); }
            assert_eq!(api.projects.open(&api, to).unwrap().id, id);
            goes_on_in(&api, to, work).await;
            assert!(!from.exists(), "nothing is written where it was");
        }
        off(&api).await;
    }
}

/// cl-1757: moved while a run waits for another of its turn, to go with it. The other's end at the old place would have it recorded, but the
/// project is open where it is now, and sends it from there under the same key.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_moved_project_sends_nothing_more_from_where_it_was() {
    let temp = tempfile::tempdir().unwrap();
    let root = project(&temp.path().join("film"), "moved-sending");
    let api = computer(temp.path());
    plain_tests::rental(&api, temp.path());
    let was = api.projects.open(&api, &root).unwrap();
    let on = On::Machine("rental".into());
    let run = SubmitRun {
        project: Some(was.id.clone()), on: on.clone(), hub: String::new(), kind: ::api::calcifer::Kind::Call, target: "minimax-h3/generate".into(), spec: Default::default(),
        inputs: vec![], held: vec![], out: None, warnings: vec![], agreed: None, stays: vec![], placed: false, prompt: Default::default(), goes: None,
    };
    let together = host::Host::for_project(&api, &was.id).together(&was, on);
    let [ready, other] = [(); 2].map(|()| together.member());
    let mut sent = Box::pin(ready.submit("a take's key", run));
    assert!((&mut sent).now_or_never().is_none());
    let moved = root.with_file_name("elsewhere");
    std::fs::rename(&root, &moved).unwrap();
    let now = api.projects.open(&api, &moved).unwrap();
    drop(other);
    assert_eq!(sent.await.unwrap_err().code, host::UNSENT);
    assert!(api.projects.store(&api, &now.id).await.unwrap().keyed("a take's key").unwrap().is_none());
    off(&api).await;
}

/// A project's folder is gone just as a run needs it, though its driver has seen it there, and is back before anything else asks. No run
/// fails for that: each waits, and goes on by itself.
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_folder_gone_for_a_moment_fails_no_run() {
    use crate::store::State;
    let temp = tempfile::tempdir().unwrap();
    let root = project(&temp.path().join("film"), "gone-a-moment");
    let api = computer(temp.path());
    let (_, link) = working(&api, &root).await.unwrap();
    let open = api.projects.open(&api, &root).unwrap();
    let owner = RunOwner::of(&open, &api.calcifer);
    let run = |id: &crate::RunId| owner.store().unwrap().run(id.as_str()).unwrap().unwrap();
    let away = root.with_file_name("away");
    let turn = api.calcifer.machine("local").unwrap().3.lock_owned().await;
    let (going, canceled) = (asked(&api, &root).await, asked(&api, &root).await);
    for id in [&going, &canceled] { crate::lock(&api.calcifer.run_owners).insert(id.to_string(), Some(owner.clone())); }

    // As it's sent.
    let placed = crate::placement::verify_project_machine(&api.calcifer.store, &open.id, &root, "local").unwrap();
    let sending = run(&going);
    std::fs::rename(&root, &away).unwrap();
    let sent = api.calcifer.deliver(&sending, "local", &link, &placed, vec![], None).await;
    std::fs::rename(&away, &root).unwrap();
    assert!(matches!(&sent, Err(crate::Stop::Waiting(_))), "{:?}", sent.err());

    // As it begins.
    for id in [&canceled, &going] {
        let mut heard = api.calcifer.subscribe();
        let gate = late(&api, &root, id).await;
        std::fs::rename(&root, &away).unwrap();
        drop(gate);
        let waits_for_it = async {
            while !matches!(heard.recv().await.unwrap(), (its, ::api::calcifer::Event::Waiting { reason, .. }) if its == *id && reason == crate::FOLDER_AWAY) {}
        };
        tokio::time::timeout(std::time::Duration::from_secs(30), waits_for_it).await.unwrap();
        std::fs::rename(&away, &root).unwrap();
        assert_eq!(stands(&api, &root, id), (State::Queued, None));
        if id == &canceled {
            // One canceled meanwhile has ended.
            owner.store().unwrap().request_cancel(id.as_str()).unwrap();
            api.calcifer.wake(id);
            until(|| !crate::lock(&api.calcifer.driving).contains_key(id)).await;
            assert_eq!((run(id).state, waits(&api, id)), (State::Settled, None));
        }
    }
    drop(turn);
    until(|| run(&going).state == State::Settled).await;
    // Its machine had it: it names no package.
    assert_eq!(run(&going).reason.unwrap().code, "invalid_source");
    assert!(api.projects.left.lock().unwrap().is_empty());

    // Gone between two looks at it is gone too. A marker that can't be read for what's in it is a refusal.
    let look = |at: &FsPath| crate::private_io::descriptor_for_mounted(at, "another", 1).unwrap_err().code.clone();
    assert_eq!(look(&root.with_file_name("gone")), crate::private_io::MOVED_AWAY);
    let damaged = root.with_file_name("damaged");
    std::fs::create_dir(&damaged).unwrap();
    std::fs::write(damaged.join(::api::machine::LOCAL_PRIVATE_MARKER), "{").unwrap();
    assert_eq!(look(&damaged), "private_storage_unavailable");
    off(&api).await;
}

/// The work of one of Calcifer's own runs finds the folder gone, which is back by then: that run alone begins again, from its kept ask, and
/// another run of the project goes on. So does one that finds it as it's taken up again.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_run_of_calcifers_own_that_found_the_folder_gone_begins_again_alone() {
    use crate::store::State;
    use ::api::calcifer::hub::job;
    let temp = tempfile::tempdir().unwrap();
    let root = project(&temp.path().join("film"), "gone-at-work");
    let api = computer(temp.path());
    working(&api, &root).await.unwrap();
    let open = api.projects.open(&api, &root).unwrap();
    let (turn, going) = at_work_in(&api, &open).await;
    let driven = || crate::lock(&api.calcifer.drivers).get(&going).map(|driver| driver.task.id());
    let (driver, store) = (driven(), RunOwner::of(&open, &api.calcifer).store().unwrap());
    let gone = || Error::new(Kind::Conflict, crate::private_io::MOVED_AWAY, "gone");
    let ask = serde_json::json!({ "target": job::PACKAGE_PUBLISH, "on": ["local"], "code": { "tree": format!("sha256:{}", "0".repeat(64)) }, "input": {} });
    let ask = serde_json::to_vec(&ask).unwrap();
    for taken_up in [false, true] {
        let mut heard = api.calcifer.events.subscribe();
        let key = format!("own-{taken_up}");
        let work = move |_| async move { if taken_up { std::future::pending().await } else { Err(gone()) } };
        let made = api.calcifer.here(Some(&open.id), &key, "digest", job::PACKAGE_PUBLISH.into(), Default::default(), &Default::default(), ask.clone(), work).await.unwrap();
        let own = crate::RunId::try_from(made.run.id.clone()).unwrap();
        if taken_up {
            crate::lock(&api.calcifer.drivers).remove(&own).unwrap().task.abort();
            api.calcifer.ended_here(&own, Err(gone()));
        }
        let row = || store.run(own.as_str()).unwrap().unwrap();
        until(|| row().state == State::Settled).await;
        // Published anew, which this computer without a Hub can't.
        let why = row().reason.unwrap().code;
        assert!(why != "calcifer_stopped" && why != crate::private_io::MOVED_AWAY, "{why}");
        let mut said = vec![];
        while let Ok((id, event)) = heard.try_recv() {
            if let (true, ::api::calcifer::Event::Waiting { reason, .. }) = (id == own, event) { said.push(reason); }
        }
        assert!(said.iter().any(|reason| reason.contains("project's files")), "{said:?}");
        assert_eq!((waits(&api, &own), driven()), (None, driver));
        assert!(api.projects.left.lock().unwrap().is_empty());
    }
    let row = || store.run(going.as_str()).unwrap().unwrap();
    assert_eq!(row().state, State::Queued);
    drop(turn);
    until(|| row().state == State::Settled).await;
    // Its machine had it: it names no package.
    assert_eq!(row().reason.unwrap().code, "invalid_source");
    drop(store);
    off(&api).await;
}

/// Whether the runs without a machine are to be placed now.
pub(super) async fn placing(api: &Arc<Api>) -> bool {
    tokio::time::timeout(std::time::Duration::from_secs(2), api.machines.placing.notified()).await.is_ok()
}

/// Nothing of the machines has runs placed any more, which a machine that comes up or a disk with more room does.
pub(super) async fn machines_quiet(api: &Arc<Api>) {
    api.machines.close();
    while placing(api).await {}
}

/// A run without a machine isn't placed while its project's folder is away. It is once the project is open again.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_run_without_a_machine_is_placed_once_its_moved_project_is_open() {
    let temp = tempfile::tempdir().unwrap();
    let root = project(&temp.path().join("film"), "unplaced-moved");
    let api = computer(temp.path());
    let id = asked_of(&api, &root, None);
    let was = api.projects.open(&api, &root).unwrap();
    crate::lock(&api.calcifer.run_owners).insert(id.to_string(), Some(RunOwner::of(&was, &api.calcifer)));
    drop(was);
    let moved = root.with_file_name("elsewhere");
    std::fs::rename(&root, &moved).unwrap();
    left(&api, "unplaced-moved", None);
    machines_quiet(&api).await;
    api.projects.open(&api, &moved).unwrap();
    assert!(placing(&api).await);
    off(&api).await;
}

/// The same after a start of Calcifer, whose machines may be ready before the project is taken up.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_run_without_a_machine_is_placed_after_a_start() {
    let temp = tempfile::tempdir().unwrap();
    let root = project(&temp.path().join("film"), "unplaced-started");
    let api = computer(temp.path());
    asked_of(&api, &root, None);
    off(&api).await;
    vault::start_tests::closed(&api);
    let api = computer(temp.path());
    machines_quiet(&api).await;
    resume(&api);
    assert!(placing(&api).await);
    off(&api).await;
}

/// This computer's machine works in the folder where a run began. One that fails there as the folder was moved is sent there again and says
/// why, up to its last attempt, whether or not anything noticed the move before it failed; one that fails in its place has failed.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_run_whose_folder_was_moved_is_sent_again() {
    use ::api::machine as v1;
    use crate::store::State;
    let temp = tempfile::tempdir().unwrap();
    let root = project(&temp.path().join("film"), "moved-from-under");
    let api = computer(temp.path());
    let (_, link) = working(&api, &root).await.unwrap();
    let open = api.projects.open(&api, &root).unwrap();
    let owner = RunOwner::of(&open, &api.calcifer);
    let store = owner.store().unwrap();
    let routed = |id: &crate::RunId| crate::lock(&api.calcifer.run_owners).insert(id.to_string(), Some(owner.clone()));
    let moved = root.with_file_name("elsewhere");
    // Run `id` fails on its machine, its project moved by `then` once the machine had it, and then moved back. It runs after the move, and
    // left its machine's line `at`, or after the move too.
    let fails = async |id: &crate::RunId, at: Option<u64>, then: &dyn Fn()| {
        store.mark_sent(id.as_str(), "local").unwrap();
        store.accept(id.as_str(), "local", &v1::RunState { id: id.to_string(), number: 1, state: "running".into(), ..Default::default() }).unwrap();
        let run = store.run(id.as_str()).unwrap().unwrap();
        routed(id);
        then();
        routed(id);
        let failed = v1::Outcome { status: "failed".into(), reason: Some(v1::Reason { code: "wasm_trap".into(), message: "it couldn't write".into(), ..Default::default() }), ..Default::default() };
        let now = crate::store::now_ms() as u64;
        let started = v1::RunState { id: id.to_string(), number: 1, state: "running".into(), starting_at_ms: at.unwrap_or(now), started_at_ms: now, ..Default::default() };
        let said = [v1::Event::State(started), v1::Event::Outcome(failed)].map(|event| Ok(v1::RunEvent { sequence: 1, at_ms: 1, event }));
        let said = futures_util::stream::iter(said);
        api.calcifer.follow(&run, "local", said, &link, &Notify::new(), false, "running".into()).await.unwrap();
        std::fs::rename(&moved, &root).ok();
        let run = store.run(id.as_str()).unwrap().unwrap();
        (run.state, run.attempt, store.record(&run).unwrap())
    };
    let id = asked(&api, &root).await;
    let rewritten = v1::Json::parse(r#"{"prompt":"as it was rewritten"}"#).unwrap();
    store.prepared(id.as_str(), Some(rewritten.clone()), None, None, &[("info", "Prompt enhanced.".into())]).unwrap();
    let again = |(state, attempt, run): (State, u32, ::api::calcifer::Run), number: u32| {
        assert_eq!((state, attempt, run.machine.as_deref()), (State::Queued, number, Some("local")));
        assert_eq!(run.retry.unwrap().to_string(), format!("attempt {number} of 3: its project's folder was moved while it ran"));
    };
    again(fails(&id, Some(1), &|| left(&api, &open.id, None)).await, 2);
    // Gone from its place as the run fails: nothing is written of it before the project is there again.
    let (state, attempt, _) = fails(&id, Some(1), &|| std::fs::rename(&root, &moved).unwrap()).await;
    assert_eq!((state, attempt, api.projects.left.lock().unwrap().len()), (State::Accepted, 2, 1));
    again(fails(&id, Some(1), &|| {}).await, 3);
    assert_eq!(store.run(id.as_str()).unwrap().unwrap().spec.payload, Some(rewritten));
    let (state, _, run) = fails(&id, Some(1), &|| left(&api, &open.id, None)).await;
    let why = run.reason.unwrap();
    assert_eq!((state, why.code.as_str()), (State::Settled, ::api::calcifer::MACHINE_LOST));
    assert!(why.message.ends_with("Leave the folder where it is and run it again."), "{}", why.message);

    // Nothing takes its work up here.
    api.projects.left.lock().unwrap().clear();
    let (state, _, run) = fails(&asked(&api, &root).await, Some(1), &|| {}).await;
    assert_eq!((state, run.reason.unwrap().code), (State::Settled, "wasm_trap".to_owned()));
    // It waited there as the folder was moved, and has its files where the project is now: what fails it is its own.
    let (state, _, run) = fails(&asked(&api, &root).await, None, &|| left(&api, &open.id, None)).await;
    assert_eq!((state, run.reason.unwrap().code), (State::Settled, "wasm_trap".to_owned()));
    drop(store);
    off(&api).await;
}

/// A copy of a project that was moved while it worked, in the very place it was moved from or around the place it was moved to: it gets
/// an id of its own, nothing of the project goes over to it, and nothing of it changes in the project.
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_copy_of_a_moved_project_has_its_own_id() {
    for (around, looked) in [(false, false), (false, true), (true, false), (true, true)] {
        let temp = tempfile::tempdir().unwrap();
        let id = format!("moved-from-its-copy-{around}-{looked}");
        let root = project(&temp.path().join("film"), &id);
        let api = computer(temp.path());
        working(&api, &root).await.unwrap();
        let was = api.projects.open(&api, &root).unwrap();
        let work = at_work_in(&api, &was).await;
        let (beside, moved) = match around {
            true => (copy(&root, &temp.path().join("copy")), root.with_file_name("copy").join("film")),
            false => (root.clone(), root.with_file_name("elsewhere")),
        };
        std::fs::rename(&root, &moved).unwrap();
        if looked { api.calcifer.at_rest(0).unwrap(); }
        if !around { copy(&moved, &beside); }
        let theirs = api.projects.open(&api, &beside).unwrap();
        assert_ne!(theirs.id, id);
        assert_eq!(stands(&api, &beside, &work.1), (crate::store::State::Settled, Some("project_copied".into())));

        assert_eq!(api.projects.open(&api, &moved).unwrap().id, id);
        goes_on_in(&api, &moved, work).await;
        assert_eq!(api.projects.open(&api, &beside).unwrap().id, theirs.id);
        off(&api).await;
    }
}

/// A run ended, and its file is still to come as the project is moved and a copy put where it was: the file comes where the project is,
/// whichever is opened first, also once nothing has the project open any more.
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_file_still_to_come_follows_its_moved_project() {
    use ::api::machine as v1;
    for copy_first in [false, true] {
        let temp = tempfile::tempdir().unwrap();
        let project_id = format!("file-to-come-{copy_first}");
        let root = project(&temp.path().join("film"), &project_id);
        let api = computer(temp.path());
        let said = "the finished picture";
        put(&working(&api, &root).await.unwrap().1, said).await;
        let id = asked(&api, &root).await;
        let owner = RunOwner::of(&api.projects.open(&api, &root).unwrap(), &api.calcifer);
        crate::lock(&api.calcifer.run_owners).insert(id.to_string(), Some(owner.clone()));
        let store = owner.store().unwrap();
        store.mark_sent(id.as_str(), "local").unwrap();
        store.accept(id.as_str(), "local", &v1::RunState { id: id.to_string(), number: 1, state: "running".into(), ..Default::default() }).unwrap();
        let product = v1::Product { output: "picture".into(), rev: 1, length: said.len() as u64, digest: ::api::ids::Digest::of(said.as_bytes()).to_string(), media_type: "text/plain".into(), ..Default::default() };
        store.settle(id.as_str(), &v1::Outcome { status: "succeeded".into(), outputs: vec![product], ..Default::default() }, 1).unwrap();

        let moved = root.with_file_name("elsewhere");
        std::fs::rename(&root, &moved).unwrap();
        copy(&moved, &root);
        let files = |at: &FsPath| std::fs::read_dir(at.join("files")).map_or(0, |files| files.count());
        let before = files(&root);
        api.calcifer.export(&id);
        until(|| !api.calcifer.exporting(&id)).await;
        assert_eq!((files(&root), store.outputs_to_export(id.as_str()).unwrap().len()), (before, 1));
        drop((store, owner));
        until(|| api.projects.now_open().is_empty()).await;

        if copy_first { assert_ne!(api.projects.open(&api, &root).unwrap().id, project_id); }
        let now = api.projects.open(&api, &moved).unwrap();
        assert_eq!(now.id, project_id);
        let store = RunOwner::of(&now, &api.calcifer).store().unwrap();
        until(|| store.outputs_to_export(id.as_str()).unwrap().is_empty()).await;
        let path = store.record(&store.run(id.as_str()).unwrap().unwrap()).unwrap().output[0].path.clone().unwrap();
        assert!(path.starts_with(&moved) && std::fs::read_to_string(&path).unwrap() == said, "{}", path.display());
        assert_ne!(api.projects.open(&api, &root).unwrap().id, project_id);
        assert_eq!(files(&root), before);
        drop(store);
        off(&api).await;
    }
}

/// A run of the project in `root` that this computer's machine has: a take's, if `key` is one's.
fn taken(api: &Arc<Api>, root: &FsPath, key: Option<&str>) -> crate::RunId {
    let id = asked_as(api, root, Some("local"), key, vec![]);
    let owner = RunOwner::of(&api.projects.open(api, root).unwrap(), &api.calcifer);
    crate::lock(&api.calcifer.run_owners).insert(id.to_string(), Some(owner.clone()));
    let store = owner.store().unwrap();
    store.mark_sent(id.as_str(), "local").unwrap();
    store.accept(id.as_str(), "local", &::api::machine::RunState { id: id.to_string(), number: 1, state: "running".into(), ..Default::default() }).unwrap();
    id
}

/// What it made: `said`, as its output number `index`.
fn made(index: u32, said: &str) -> ::api::machine::Product {
    let digest = ::api::ids::Digest::of(said.as_bytes()).to_string();
    ::api::machine::Product { output: "text".into(), index, rev: 1, length: said.len() as u64, digest, media_type: "text/plain".into(), ..Default::default() }
}

/// What the files of the project in `root` say.
fn kept(root: &FsPath) -> Vec<String> {
    let files = std::fs::read_dir(vault::resolve_path(root).unwrap().join("files")).into_iter().flatten();
    let mut said: Vec<String> = files.map(|file| std::fs::read_to_string(file.unwrap().path()).unwrap()).collect();
    said.sort();
    said
}

/// A take is canceled, or its box deleted for good, just as its file is done: before the file lands, right after its project has listed it, or
/// before a restart. Nobody claims the file any more: it goes, nothing is owed from then on, and nobody is told that the disk refused it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_file_that_nobody_claims_is_not_fetched_again() {
    let mut wrong = vec![];
    for (n, (deleted, when)) in [false, true].into_iter().flat_map(|deleted| ["before", "listed", "restart"].map(|when| (deleted, when))).enumerate() {
        let temp = tempfile::tempdir().unwrap();
        let root = project(&temp.path().join("film"), &format!("unclaimed-{n}"));
        let mut api = computer(temp.path());
        let said = "a picture that nobody wants";
        put(&working(&api, &root).await.unwrap().1, said).await;
        api.machines.reach("local").await.unwrap();
        let id = taken(&api, &root, Some(&format!("project-{n:032x}")));
        let store = RunOwner::of(&api.projects.open(&api, &root).unwrap(), &api.calcifer).store().unwrap();
        let (number, digest) = (store.run(id.as_str()).unwrap().unwrap().number, made(0, said).digest);

        let folder = Folder::at(&root);
        match deleted {
            false => folder.update_walk(|walk| drop(walk.walk.runs.insert(number, None))).unwrap(),
            true => folder.update_lock(|lock| {
                let files = folder::Files::from([("text".into(), digest.clone())]);
                lock.asset_mut("shot", "text").versions.push(folder::Version { number: 1, run: Some(number), run_id: Some(id.clone()), files, ..Default::default() });
            }).unwrap(),
        }
        let at = root.clone();
        let let_go = move || {
            assert_eq!(kept(&at).len(), usize::from(when == "listed"));
            if deleted {
                folder.update_lock(|lock| drop(lock.bury("shot"))).unwrap();
                purge::purge(&folder, now_ms() + purge::window_ms() + 1).unwrap();
            } else {
                folder.update_walk(|walk| {
                    walk.walk.runs.remove(&number);
                    walk.walk.landing.retain(|row| row.run != number);
                }).unwrap();
                folder.drop_unused(&[digest]).unwrap();
            }
            assert!(kept(&at).is_empty());
        };
        match when {
            "listed" => crate::lock(&crate::outputs::LISTED).push((id.clone(), Box::new(let_go))),
            _ => let_go(),
        }
        store.settle(id.as_str(), &::api::machine::Outcome { status: "succeeded".into(), outputs: vec![made(0, said)], ..Default::default() }, 1).unwrap();
        assert_eq!(store.outputs_to_export(id.as_str()).unwrap().len(), 1);
        drop(store);
        if when != "restart" { api.calcifer.export(&id); }

        for start in 0..2 {
            if start == 1 || when == "restart" {
                off(&api).await;
                drop(api);
                api = computer(temp.path());
            }
            let open = api.projects.open(&api, &root).unwrap();
            drop(api.projects.store(&api, &open.id).await.unwrap());
            let store = RunOwner::of(&open, &api.calcifer).store().unwrap();
            let owes = || !store.outputs_to_export(id.as_str()).unwrap().is_empty() || api.calcifer.exporting(&id);
            let began = Instant::now();
            while owes() && start == 0 && began.elapsed().as_secs() < 15 { tokio::time::sleep(std::time::Duration::from_millis(20)).await; }
            let warned = store.run(id.as_str()).unwrap().unwrap().warnings;
            if owes() || !warned.is_empty() || !kept(&root).is_empty() {
                wrong.push(format!("deleted: {deleted}, {when}, start {start}: owes: {}, {:?}, {warned:?}", owes(), kept(&root)));
            }
        }
        off(&api).await;
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// Who reads an output waits while a later version of it takes the place of the saved one, until that's on the disk; a first one holds nobody up.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_later_version_of_an_output_holds_its_readers_until_it_is_saved() {
    let temp = tempfile::tempdir().unwrap();
    let root = project(&temp.path().join("film"), "twice");
    let api = computer(temp.path());
    let link = working(&api, &root).await.unwrap().1;
    let said = ["the first version", "the second version"];
    for said in said { put(&link, said).await; }
    api.machines.reach("local").await.unwrap();
    let id = taken(&api, &root, None);
    let store = RunOwner::of(&api.projects.open(&api, &root).unwrap(), &api.calcifer).store().unwrap();
    for (rev, said) in (1..).zip(said) {
        let (free, calcifer) = (Arc::new(std::sync::OnceLock::new()), api.calcifer.clone());
        let seen = free.clone();
        crate::lock(&crate::outputs::LISTED).push((id.clone(), Box::new(move || seen.set(calcifer.exports.serves()).unwrap())));
        let product = ::api::machine::Product { rev, ..made(0, said) };
        store.observe(id.as_str(), crate::store::Batch { cursor: rev, products: vec![product], ..Default::default() }).unwrap();
        api.calcifer.export(&id);
        until(|| store.outputs_to_export(id.as_str()).unwrap().is_empty() && !api.calcifer.exporting(&id)).await;
        assert_eq!((free.get(), kept(&root)), (Some(&(rev == 1)), vec![said.to_owned()]));
        assert!(api.calcifer.exports.serves());
    }
    drop(store);
    off(&api).await;
}

/// The disk refuses a take's file once its project has listed it. It lands again, and stays: the take has it on its way, canceled or not.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_take_keeps_its_file_that_lands_twice() {
    use std::os::unix::fs::PermissionsExt as _;
    let temp = tempfile::tempdir().unwrap();
    let root = project(&temp.path().join("film"), "lands-twice");
    let api = computer(temp.path());
    let said = "a picture on its way";
    put(&working(&api, &root).await.unwrap().1, said).await;
    api.machines.reach("local").await.unwrap();
    let id = taken(&api, &root, Some(&format!("project-{:032x}", 1)));
    let store = RunOwner::of(&api.projects.open(&api, &root).unwrap(), &api.calcifer).store().unwrap();
    let (folder, number) = (Folder::at(&root), store.run(id.as_str()).unwrap().unwrap().number);
    folder.update_walk(|walk| drop(walk.walk.runs.insert(number, None))).unwrap();
    let landings = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    // Nothing can be refused to root, for whom it lands once.
    for mode in [0o000, 0o444] {
        let (files, landings) = (root.join("files"), landings.clone());
        crate::lock(&crate::outputs::LISTED).push((id.clone(), Box::new(move || {
            landings.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            for file in std::fs::read_dir(files).unwrap() { std::fs::set_permissions(file.unwrap().path(), std::fs::Permissions::from_mode(mode)).unwrap(); }
        })));
    }
    store.settle(id.as_str(), &::api::machine::Outcome { status: "canceled".into(), outputs: vec![made(0, said)], ..Default::default() }, 1).unwrap();
    api.calcifer.export(&id);
    until(|| store.outputs_to_export(id.as_str()).unwrap().is_empty()).await;
    let again = landings.load(std::sync::atomic::Ordering::Relaxed) == 2;
    assert_eq!(store.run(id.as_str()).unwrap().unwrap().warnings.len(), usize::from(again));
    assert_eq!((kept(&root), folder.walk_now().unwrap().walk.landing.len()), (vec![said.to_owned()], 1));
    drop(store);
    off(&api).await;
}

/// What a run had finished is saved, whatever stops it: a cancel after the second of several pictures, or a lock, once its project is open
/// again. So is a finished take's file that a lock kept from coming. (A canceled take keeps none: nobody claims it.)
#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn what_a_run_had_finished_is_saved() {
    use vault::locking_tests::{VAULT_TEST_SERIAL, clocks_off, locked_and_opened, open_test_vault};
    let _serial = VAULT_TEST_SERIAL.lock().await;
    for (lock, take) in [(false, false), (true, false), (true, true)] {
        let case = format!("a lock: {lock}, a take: {take}");
        let temp = tempfile::tempdir().unwrap();
        let api = computer(temp.path());
        let vault = lock.then(|| open_test_vault(&api, temp.path(), "finished", "one"));
        let root = vault.as_ref().map_or_else(|| project(&temp.path().join("film"), "canceled-later"), |vault| vault.root.clone());
        clocks_off(&root);
        let link = working(&api, &root).await.unwrap().1;
        let said = &["the first picture", "the second picture"][..if take { 1 } else { 2 }];
        for said in said { put(&link, said).await; }
        api.machines.reach("local").await.unwrap();
        let id = taken(&api, &root, take.then(|| format!("project-{:032x}", 2)).as_deref());
        let products: Vec<_> = (0..).zip(said).map(|(index, said)| made(index, said)).collect();
        let store = || RunOwner::of(&api.projects.open(&api, &root).unwrap(), &api.calcifer).store().unwrap();
        let ended = |status: &str| ::api::machine::Outcome { status: status.into(), outputs: products.clone(), ..Default::default() };
        if take {
            let (number, files) = (store().run(id.as_str()).unwrap().unwrap().number, folder::Files::from([("text".into(), products[0].digest.clone())]));
            let version = folder::Version { number: 1, run: Some(number), run_id: Some(id.clone()), files, ..Default::default() };
            Folder::at(&vault::resolve_path(&root).unwrap()).update_lock(|lock| lock.asset_mut("shot", "text").versions.push(version)).unwrap();
            store().settle(id.as_str(), &ended("succeeded"), 1).unwrap();
        } else if lock {
            store().observe(id.as_str(), crate::store::Batch { cursor: 1, products: products.clone(), ..Default::default() }).unwrap();
        } else {
            store().request_cancel(id.as_str()).unwrap();
            store().settle(id.as_str(), &ended("canceled"), 1).unwrap();
            api.calcifer.export(&id);
        }
        if let Some(vault) = &vault { tokio::task::block_in_place(|| locked_and_opened(&api, vault)); }
        let open = api.projects.open(&api, &root).unwrap();
        drop(api.projects.store(&api, &open.id).await.unwrap());
        until(|| store().outputs_to_export(id.as_str()).unwrap().is_empty()).await;
        let status = if take { ::api::calcifer::Status::Completed } else { ::api::calcifer::Status::Canceled };
        assert_eq!((store().run(id.as_str()).unwrap().unwrap().status, kept(&root)), (Some(status), said.iter().map(|said| said.to_string()).collect()), "{case}");
        off(&api).await;
    }
}

/// What waits for a machine is placed anew once its project chooses others.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_choice_of_machines_places_what_waits() {
    let temp = tempfile::tempdir().unwrap();
    let root = project(&temp.path().join("film"), "chooses-anew");
    let api = computer(temp.path());
    let id = api.projects.open(&api, &root).unwrap().id.clone();
    machines_quiet(&api).await;
    let chose = super::machines(axum::extract::State(api.clone()), axum::extract::Path(id), Ok(r#"{"machines": []}"#.into())).await;
    assert!(chose.is_ok() && placing(&api).await);
    off(&api).await;
}

/// Written into, `cp` ends at "File exists".
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_copy_on_its_way_to_where_a_project_was_is_left_alone() {
    let temp = tempfile::tempdir().unwrap();
    let id = "copied-to-where-it-was";
    let root = project(&temp.path().join("film"), id);
    let api = computer(temp.path());
    working(&api, &root).await.unwrap();
    let was = api.projects.open(&api, &root).unwrap();
    let going = asked(&api, &root).await;
    // The project's store reads by a connection that's idle, and opens another if none is: the test's own reads go by these.
    fn reads_at_once(store: &ProjectStore, reads: usize) {
        store.read(|_| { if reads > 1 { reads_at_once(store, reads - 1); } Ok(()) }).unwrap();
    }
    reads_at_once(&RunOwner::of(&was, &api.calcifer).store().unwrap(), 8);
    let moved = root.with_file_name("elsewhere");
    std::fs::rename(&root, &moved).unwrap();
    std::fs::create_dir(&root).unwrap();
    std::fs::copy(moved.join(db::DB), root.join(db::DB)).unwrap();
    api.calcifer.attach_project(&RunOwner::of(&was, &api.calcifer).store().unwrap()).unwrap();
    until(|| !crate::lock(&api.calcifer.drivers).contains_key(&going)).await;
    assert_eq!(std::fs::read_dir(&root).unwrap().map(|file| file.unwrap().file_name()).collect::<Vec<_>>(), [db::DB]);

    // Opened before what lies where it was, it's still the project, and that is the copy.
    assert_eq!(api.projects.open(&api, &moved).unwrap().id, id);
    until(|| stands(&api, &moved, &going).0 == crate::store::State::Settled).await;
    assert_eq!(stands(&api, &moved, &going).1.as_deref(), Some("invalid_source"));
    assert_ne!(api.projects.open(&api, &root).unwrap().id, id);
    off(&api).await;
}

/// A run's driver has its turn in its project's folder only once that was moved, with a copy on its way there and the project open where it
/// is: nothing is opened or written in the copy, and a file half copied there is nothing of the run's, which goes on with the project.
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_late_driver_takes_nothing_from_a_copy_where_its_project_was() {
    for half in [false, true] {
        let temp = tempfile::tempdir().unwrap();
        let id = format!("late-driver-{half}");
        let root = project(&temp.path().join("film"), &id);
        let api = computer(temp.path());
        working(&api, &root).await.unwrap();
        let was = api.projects.open(&api, &root).unwrap();
        let turn = api.calcifer.machine("local").unwrap().3.lock_owned().await;
        let going = asked(&api, &root).await;
        crate::lock(&api.calcifer.run_owners).insert(going.to_string(), Some(RunOwner::of(&was, &api.calcifer)));
        let drivers = |many: usize| crate::lock(&api.calcifer.driving).get(&going).copied().unwrap_or_default() == many;
        let gate = late(&api, &root, &going).await;
        let moved = root.with_file_name("elsewhere");
        std::fs::rename(&root, &moved).unwrap();
        std::fs::create_dir(&root).unwrap();
        std::fs::copy(moved.join(db::DB), root.join(db::DB)).unwrap();
        if half { std::fs::write(root.join(::api::machine::LOCAL_PRIVATE_MARKER), "").unwrap(); }
        let there = || std::fs::read_dir(&root).unwrap().map(|file| file.unwrap().file_name()).collect::<BTreeSet<_>>();
        let copied = there();
        let heard = api.calcifer.subscribe();
        assert_eq!(api.projects.open(&api, &moved).unwrap().id, id);
        until(|| drivers(2)).await;
        drop(gate);
        until(|| drivers(1)).await;
        assert_eq!(there(), copied, "{half}");
        goes_on_in(&api, &moved, (turn, going.clone())).await;
        waited_until_it_opened(heard, &going);
        off(&api).await;
    }
}

/// Whoever followed run `id` heard that it waits until its project is opened, and then that it waits no more.
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[track_caller]
fn waited_until_it_opened(mut heard: tokio::sync::broadcast::Receiver<(crate::RunId, ::api::calcifer::Event)>, id: &crate::RunId) {
    let mut waited = vec![];
    while let Ok((its, event)) = heard.try_recv() {
        if let (true, ::api::calcifer::Event::Waiting { reason, .. }) = (its == *id, event) { waited.push(reason); }
    }
    assert!(waited.iter().skip_while(|reason| *reason != crate::LET_GO).any(String::is_empty), "{waited:?}");
}

/// A run's driver finds by itself that the project's folder was moved, as the run is sent.
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_run_says_that_it_waits_until_its_moved_project_is_opened() {
    let temp = tempfile::tempdir().unwrap();
    let root = project(&temp.path().join("film"), "says-it-waits");
    let api = computer(temp.path());
    working(&api, &root).await.unwrap();
    let was = api.projects.open(&api, &root).unwrap();
    let (turn, going) = at_work_in(&api, &was).await;
    let heard = api.calcifer.subscribe();
    let moved = root.with_file_name("elsewhere");
    std::fs::rename(&root, &moved).unwrap();
    drop(turn);
    until(|| !crate::lock(&api.calcifer.driving).contains_key(&going)).await;
    // Whatever its driver still found out as it was let go.
    api.calcifer.waiting(&going, "waiting for its machine".into());
    api.calcifer.not_waiting(&going);
    assert_eq!(waits(&api, &going).as_deref(), Some(crate::LET_GO));

    let open = api.projects.open(&api, &moved).unwrap();
    until(|| stands(&api, &moved, &going).0 == crate::store::State::Settled).await;
    // Its machine had it: it names no package.
    assert_eq!(stands(&api, &moved, &going).1.as_deref(), Some("invalid_source"));
    until(|| open.folder.walk_now().unwrap().walk.asks.is_empty()).await;
    waited_until_it_opened(heard, &going);
    off(&api).await;
}

/// Its project's folder moved, a run's journal can't be read where it was: its driver lets the project go, and doesn't ask for good.
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_driver_that_can_t_read_its_moved_project_lets_it_go() {
    let temp = tempfile::tempdir().unwrap();
    let root = project(&temp.path().join("film"), "lets-it-go");
    let api = computer(temp.path());
    working(&api, &root).await.unwrap();
    let was = api.projects.open(&api, &root).unwrap();
    let going = asked(&api, &root).await;
    crate::lock(&api.calcifer.run_owners).insert(going.to_string(), Some(RunOwner::of(&was, &api.calcifer)));
    let moved = root.with_file_name("elsewhere");
    std::fs::rename(&root, &moved).unwrap();
    let wake = Notify::new();
    tokio::time::timeout(std::time::Duration::from_secs(30), api.calcifer.follow_to_end(&going, &wake)).await.unwrap();

    assert_eq!(api.projects.open(&api, &moved).unwrap().id, "lets-it-go");
    until(|| stands(&api, &moved, &going).0 == crate::store::State::Settled).await;
    // Its machine had it: it names no package.
    assert_eq!(stands(&api, &moved, &going).1.as_deref(), Some("invalid_source"));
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
    until(|| waits(&api, &id).is_some_and(|why| why.contains("objects.sqlite3 is open in another program"))).await;
    assert_eq!(stands(&api, &root, &id), (crate::store::State::Queued, None));
    // How the run that was left ends is the engine's to test.
    runs.execute("DELETE FROM executions WHERE idempotency_key='left'", []).unwrap();
    other.execute_batch("ROLLBACK").unwrap();
    until(|| stands(&api, &root, &id).0 == crate::store::State::Settled).await;
    // Its machine had it: it names no package.
    assert_eq!(stands(&api, &root, &id).1.as_deref(), Some("invalid_source"));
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
    let was = api.projects.open(&api, &root).unwrap();
    let work = at_work_in(&api, &was).await;

    let moved = root.with_file_name("elsewhere");
    std::fs::rename(&root, &moved).unwrap();
    std::os::unix::fs::symlink(&moved, &root).unwrap();
    assert_eq!(api.projects.open(&api, &root).unwrap().id, "two-paths");
    goes_on_in(&api, &moved, work).await;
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

/// `/v1/project-files/<name>?project=<named>`, as a client asks.
fn asks(api: &Arc<Api>, named: &str, name: &str) -> (State<Arc<Api>>, Query<crate::runs::files::UploadScope>, Path<String>) {
    (State(api.clone()), Query::try_from_uri(&format!("/?project={named}").parse().unwrap()).unwrap(), Path(name.to_owned()))
}

/// The first half of `said` sent to the project `named` and held there, by a client that has yet to send the rest.
async fn half_sent(api: &Arc<Api>, named: &str, said: &'static str) -> (tokio::sync::mpsc::Sender<axum::body::Bytes>, tokio::task::JoinHandle<Result<StatusCode, Error>>) {
    use futures_util::StreamExt as _;
    let name = ::api::ids::Digest::of(said.as_bytes()).to_string();
    let (client, mut sent) = tokio::sync::mpsc::channel::<axum::body::Bytes>(1);
    let body = axum::body::Body::from_stream(futures_util::stream::poll_fn(move |cx| sent.poll_recv(cx)).map(Ok::<_, std::io::Error>));
    let headers = HeaderMap::from_iter([(axum::http::header::CONTENT_LENGTH, said.len().into())]);
    let (state, scope, path) = asks(api, named, &name);
    let answer = tokio::spawn(async move { crate::runs::files::project_put(state, scope, path, headers, body).await.map(|answer| answer.status()).map_err(|refused| refused.0) });
    client.send(said[..said.len() / 2].into()).await.unwrap();
    let began = Instant::now();
    loop {
        let (state, scope, path) = asks(api, named, &name);
        let held = crate::runs::files::project_head(state, scope, path).await.map_err(|refused| refused.0).unwrap();
        if held.headers()[::api::machine::HELD] == format!("0-{}", said.len() / 2 - 1) { return (client, answer) }
        assert!(began.elapsed().as_secs() < 30, "its first half never landed");
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
}

fn sent_to(root: &FsPath, said: &str) -> Option<Vec<u8>> {
    crate::runs::files::held_for(root, &::api::ids::Digest::of(said.as_bytes())).map(|held| std::fs::read(held).unwrap())
}

/// Moved by hand after files were sent to it, and back while one is: nothing of it stays open where it was. A file on its way goes on where
/// the project is, or, if it isn't open there yet or its start isn't there, its sender is told and sends it again.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn files_are_sent_to_a_project_where_it_is_now() {
    let ours = |at: &FsPath| tensorfs::store::StoreWriter::open_exclusive(at.join(".vault-uploads")).is_err();
    for how in ["opened", "looked", "unnoticed", "copied"] {
        let temp = tempfile::tempdir().unwrap();
        let id = format!("sent-to-{how}");
        let root = project(&temp.path().join("film"), &id);
        let api = computer(temp.path());
        api.projects.open(&api, &root).unwrap();
        crate::runs::files::hold_in(&api, &id, b"sent before").unwrap();
        let moved = root.with_file_name("elsewhere");
        std::fs::rename(&root, &moved).unwrap();
        assert!(ours(&moved));
        if how == "looked" { api.calcifer.at_rest(0).unwrap(); } else { api.projects.open(&api, &moved).unwrap(); }
        until(|| !ours(&moved)).await;
        api.projects.open(&api, &moved).unwrap();
        let busy = tensorfs::store::StoreWriter::open_exclusive(moved.join(".vault-uploads")).unwrap();
        let refused = crate::runs::files::hold_in(&api, &id, b"sent after").unwrap_err();
        assert!(refused.code == "file_held" && refused.transient(), "{refused:?}");
        let (state, scope, name) = asks(&api, &id, &::api::ids::Digest::of(b"sent before").to_string());
        assert_eq!(crate::runs::files::project_head(state, scope, name).await.unwrap().status(), StatusCode::NOT_FOUND);
        drop(busy);
        crate::runs::files::hold_in(&api, &id, b"sent after").unwrap();
        assert!(!root.exists(), "nothing is written where it was");

        let said = "sent as it moved";
        let (client, answer) = half_sent(&api, "elsewhere", said).await;
        std::fs::rename(&moved, &root).unwrap();
        // Copied to another drive before what was sent last.
        if how == "copied" { std::fs::remove_dir_all(root.join(".vault-uploads/tmp")).unwrap(); }
        match how {
            "opened" | "copied" => { api.projects.open(&api, &root).unwrap(); }
            "looked" => { api.calcifer.at_rest(0).unwrap(); }
            _ => {}
        }
        // Refused already if it was looked for.
        let _ = client.send(said[said.len() / 2..].into()).await;
        drop(client);
        let answer = answer.await.unwrap();
        if let ("opened", Ok(status)) = (how, &answer) {
            assert_eq!(*status, StatusCode::CREATED);
        } else {
            // Also as "opened", if it comes to the new place before its store has closed in the old one.
            let told = if matches!(how, "opened" | "copied") { "file_held" } else { "project_unknown" };
            assert_eq!(answer.unwrap_err().code, told, "{how}");
            if told == "project_unknown" { until(|| !ours(&root)).await; }
            api.projects.open(&api, &root).unwrap();
            // Refused until that has closed, as a client is, which asks again.
            until(|| crate::runs::files::hold_in(&api, &id, b"sent after").is_ok()).await;
            let (state, scope, name) = asks(&api, &id, &::api::ids::Digest::of(said.as_bytes()).to_string());
            let headers = HeaderMap::from_iter([(axum::http::header::CONTENT_LENGTH, said.len().into())]);
            assert!(crate::runs::files::project_put(state, scope, name, headers, said.into()).await.unwrap().status().is_success(), "{how}");
        }
        for said in ["sent before", "sent after", said] { assert_eq!(sent_to(&root, said).as_deref(), Some(said.as_bytes()), "{how}"); }
        assert!(!moved.exists(), "nothing is written where it was");
        off(&api).await;
    }
}

/// A copy is put where a project was, and the project stays beside it: files reach both, whichever opens first.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn files_are_sent_to_a_moved_project_and_to_the_copy_in_its_place() {
    for moved_first in [false, true] {
        let temp = tempfile::tempdir().unwrap();
        let id = format!("sent-to-both-{moved_first}");
        let root = project(&temp.path().join("film"), &id);
        let api = computer(temp.path());
        api.projects.open(&api, &root).unwrap();
        crate::runs::files::hold_in(&api, &id, b"sent before").unwrap();
        // It closes.
        api.projects.lingering.lock().unwrap().clear();
        let aside = root.with_file_name("film-old");
        std::fs::rename(&root, &aside).unwrap();
        copy(&aside, &root);
        for at in if moved_first { [&aside, &root] } else { [&root, &aside] } {
            let open = api.projects.open(&api, at).unwrap();
            until(|| crate::runs::files::hold_in(&api, &open.id, b"sent after").is_ok()).await;
            assert_eq!(sent_to(at, "sent after").as_deref(), Some(&b"sent after"[..]));
        }
        off(&api).await;
    }
}

/// A look at the known projects misses the folder of one that's moved, and ends only after it was opened where it is now. It stays known by its
/// id. Once its folder is gone from there too, it isn't.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_moved_project_stays_known_though_an_earlier_look_missed_it() {
    let temp = tempfile::tempdir().unwrap();
    let (was, now) = (project(&temp.path().join("film"), "looked-at"), temp.path().join("moved"));
    let api = computer(temp.path());
    drop(api.projects.store(&api, was.to_str().unwrap()).await.unwrap());
    let looked_at: Vec<_> = api.calcifer.store().known_projects().unwrap().into_iter().map(|entry| (entry.id, entry.path)).collect();
    assert_eq!(looked_at, [("looked-at".to_owned(), was.clone())]);
    std::fs::rename(&was, &now).unwrap();
    drop(api.projects.store(&api, now.to_str().unwrap()).await.unwrap());
    assert!(!let_go(&api, &looked_at).unwrap());
    let found = async || api.projects.store(&api, "looked-at").await.map(|store| store.project_id().to_owned()).map_err(|why| why.code.to_string());
    assert_eq!(found().await, Ok("looked-at".to_owned()));
    std::fs::rename(&now, &was).unwrap();
    assert_eq!(found().await, Err("project_unknown".to_owned()));
    off(&api).await;
}

/// An open that began before a project was moved ends after it was opened where it is now: it doesn't put the old folder in its place, and
/// whoever asked by its id finds it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_late_open_doesnt_bring_a_moved_projects_old_folder_back() {
    let temp = tempfile::tempdir().unwrap();
    let (was, now) = (project(&temp.path().join("film"), "opened-late"), temp.path().join("moved"));
    let api = computer(temp.path());
    let late = api.projects.open(&api, &was).unwrap();
    let place = Place::of(&was);
    std::fs::rename(&was, &now).unwrap();
    drop(api.projects.store(&api, now.to_str().unwrap()).await.unwrap());
    let store = api.calcifer.store();
    // As each that writes the index asks.
    for still in [&(|| late.in_place()) as &dyn Fn() -> bool, &|| place.still()] {
        let ended = store.project_opened_while(&late.id, &was, None, Some(&late.code), still);
        assert!(matches!(ended, Err(crate::store::StoreError::ProjectMoved)), "{ended:?}");
    }
    // Whatever it ran into on the way, that's what it says; of a folder that never was a project, what it ran into.
    let ran_into = || Folder::not_a_project(&was);
    assert_eq!((place.why(ran_into()).code.as_str(), Place::of(&was).why(ran_into()).code.as_str()), (crate::private_io::MOVED_AWAY, "project_not_found"));
    drop(late);
    assert_eq!(store.known_project("opened-late").unwrap().map(|entry| entry.path), Some(now));
    assert_eq!(api.projects.store(&api, "opened-late").await.unwrap().project_id(), "opened-late");
    off(&api).await;
}

/// An open that has read which project it has finds it where it was moved meanwhile, by hand or by a rename in Cozy: it doesn't take itself for a
/// copy of that one, whose id and whose runs under way stay as they are.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_late_open_leaves_a_moved_project_its_id_and_its_runs() {
    for in_cozy in [false, true] {
        let temp = tempfile::tempdir().unwrap();
        let id = format!("moved-under-an-open-{in_cozy}");
        let (was, now) = (project(&temp.path().join("film"), &id), temp.path().join("moved"));
        let api = computer(temp.path());
        let going = asked(&api, &was).await;
        until(|| api.projects.now_open().is_empty()).await;
        let place = Place::of(&was);
        let late = tokio::task::block_in_place(|| Folder::open_with(&was, api.machines.hubs.home(), |folder| {
            // As a load that brings something up to date leaves it.
            folder.update_lock(|_| ())?;
            // As `identify_loaded` goes, stopped once it has read this.
            let (kept, code, keys, review) = (folder.canonical_identity()?, folder.public_code()?, folder.keys()?, folder.key_review()?);
            match in_cozy {
                true => drop(vault::relocate(&api, &was, &vault::Relocation::Rename(now.clone()))?),
                false => std::fs::rename(&was, &now).unwrap(),
            }
            assert_eq!(api.projects.open(&api, &now)?.id, id);
            identify_with(&api, &was, kept, code, keys, review, &|| place.still(), |keep| match keep {
                Keep::Identity { id, name, code } => folder.set_identity(id, name, code),
                Keep::Key { key, fresh } => folder.set_key_now(key, fresh).map(drop),
            }).map(drop)
        }));
        let opened = api.projects.open(&api, &now).unwrap().id.clone();
        // What a machine has of a project that's nowhere goes as the machine starts.
        let got = (opened, stands(&api, &now, &going), nowhere(api.calcifer.store(), &id));
        assert_eq!(got, (id.clone(), (crate::store::State::Queued, None), false), "renamed in Cozy: {in_cozy}");
        assert_eq!(late.err().map(|why| why.code.to_string()).as_deref(), Some(crate::private_io::MOVED_AWAY));
        assert_eq!(api.projects.store(&api, &id).await.unwrap().project_id(), id);
        // Its run starts that one by now.
        api.machines.local_up().await.unwrap();
        off(&api).await;
    }
}

/// One that had all but ended, too: it doesn't take the place of the project that's open where it was moved, whose run goes on, and every
/// request still finds both.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_late_open_takes_nothing_from_the_open_project() {
    let temp = tempfile::tempdir().unwrap();
    let (was, now) = (project(&temp.path().join("film"), "open-elsewhere"), temp.path().join("moved"));
    let api = computer(temp.path());
    let going = asked(&api, &was).await;
    until(|| api.projects.now_open().is_empty()).await;
    let late = api.projects.load(&api, &was).unwrap();
    std::fs::rename(&was, &now).unwrap();
    let open = api.projects.open(&api, &now).unwrap();
    drop(api.projects.store(&api, "open-elsewhere").await.unwrap());
    // Its run holds the project, as a driver does.
    let held = RunOwner::of(&open, &api.calcifer);
    crate::lock(&api.calcifer.run_owners).insert(going.to_string(), Some(held.clone()));

    let ended = tokio::task::block_in_place(|| api.projects.take(&api, late));
    assert_eq!(ended.err().map(|why| why.code.to_string()).as_deref(), Some(crate::private_io::MOVED_AWAY));
    for _ in 0..3 {
        let store = api.projects.store(&api, "open-elsewhere").await.unwrap();
        assert!(Arc::ptr_eq(&api.projects.open_now("open-elsewhere").unwrap(), &open));
        assert!(store.run(going.as_str()).unwrap().is_some());
    }
    drop(held);
    api.machines.local_up().await.unwrap();
    off(&api).await;
}

/// A request that began before the move takes up the project's runs for its old folder, after the open project let go of them: that one takes
/// them up all the same, and the late one finds it where it is now.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_late_request_takes_no_run_from_the_open_project() {
    let temp = tempfile::tempdir().unwrap();
    let (was, now) = (project(&temp.path().join("film"), "taken-up-late"), temp.path().join("moved"));
    let api = computer(temp.path());
    vault::locking_tests::silent_machine(&api, "away", temp.path().join("away.key")).await;
    let going = asked_of(&api, &was, Some("away"));
    let late = RunOwner::of(&api.projects.open(&api, &was).unwrap(), &api.calcifer);
    let routed = |owner: &RunOwner| crate::lock(&api.calcifer.run_owners).insert(going.to_string(), Some(owner.clone()));
    std::fs::rename(&was, &now).unwrap();
    let open = api.projects.open(&api, &now).unwrap();
    routed(&late);
    for _ in 0..2 {
        let store = api.projects.store(&api, "taken-up-late").await.unwrap();
        let run = store.run(going.as_str()).unwrap().unwrap();
        assert!(run.state != crate::store::State::Settled, "{:?}", run.reason);
    }
    let here = RunOwner::of(&open, &api.calcifer);
    let goes_here = || crate::lock(&api.calcifer.run_owners).get(going.as_str()).is_some_and(|owner| owner.as_ref().is_some_and(|owner| owner.same_view(&here)));
    assert!(goes_here());
    // What drives a run for the old folder sees it gone only now: it stops, and takes nothing from the open project.
    routed(&late);
    assert!(api.calcifer.waits_for_folder(&going));
    assert!(api.calcifer.owner_of("taken-up-late").is_some_and(|owner| owner.same_view(&here)));
    drop(api.projects.store(&api, "taken-up-late").await.unwrap());
    assert!(goes_here());
    drop((late, open));
    off(&api).await;
}

/// Two opens at its new place find it open at the old one. The one that gets to stop it only once the other is through takes nothing from
/// the project that's open now, nor its run.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_moved_project_is_stopped_once() {
    let temp = tempfile::tempdir().unwrap();
    let (was, now) = (project(&temp.path().join("film"), "stopped-once"), temp.path().join("moved"));
    let api = computer(temp.path());
    vault::locking_tests::silent_machine(&api, "away", temp.path().join("away.key")).await;
    let going = asked_of(&api, &was, Some("away"));
    let old = api.projects.open(&api, &was).unwrap();
    std::fs::rename(&was, &now).unwrap();
    let open = api.projects.open(&api, &now).unwrap();
    drop(api.projects.store(&api, "stopped-once").await.unwrap());
    stop(&api, &old).unwrap();
    assert!(crate::lock(&api.calcifer.run_owners).contains_key(going.as_str()), "its run is let go");
    assert!(Arc::ptr_eq(&open, &api.projects.open(&api, &now).unwrap()), "it's open twice");
    drop(api.projects.store(&api, "stopped-once").await.unwrap());
    drop((old, open));
    off(&api).await;
}

/// A request from before the move still drives and exports the project's run for its old folder as the new opening takes the run up. Both end
/// there, and the run is driven and can be exported here, whether anybody asks for the project again or not.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_moved_projects_run_is_followed_on() {
    let temp = tempfile::tempdir().unwrap();
    let (was, now) = (project(&temp.path().join("film"), "followed-on"), temp.path().join("moved"));
    let api = computer(temp.path());
    vault::locking_tests::silent_machine(&api, "away", temp.path().join("away.key")).await;
    let going = asked_of(&api, &was, Some("away"));
    let late = RunOwner::of(&api.projects.open(&api, &was).unwrap(), &api.calcifer);
    std::fs::rename(&was, &now).unwrap();
    let open = api.projects.open(&api, &now).unwrap();
    crate::lock(&api.calcifer.run_owners).insert(going.to_string(), Some(late.clone()));
    // Its exporter finds the folder gone and the project open elsewhere: it leaves nothing behind that another would wait for.
    api.calcifer.export(&going);
    for _ in 0..200 { if !api.calcifer.exporting(&going) { break; } tokio::time::sleep(std::time::Duration::from_millis(5)).await; }
    assert!(!api.calcifer.exporting(&going), "an exporter that has ended counts as going");
    // Its driver looks only once the run is taken up here.
    let looks = Arc::new(tokio::sync::Notify::new());
    let (ended, ends) = tokio::sync::oneshot::channel::<()>();
    let (calcifer, id, look) = (api.calcifer.clone(), going.clone(), looks.clone());
    api.calcifer.stop_driving(&[going.to_string()].into());
    api.calcifer.start_driver(going.clone(), |_| async move {
        look.notified().await;
        calcifer.driver_done(&id);
        let _ = ended.send(());
    });
    drop(api.projects.store(&api, "followed-on").await.unwrap());
    looks.notify_one();
    let _ = ends.await;
    let followed = || crate::lock(&api.calcifer.drivers).contains_key(&going);
    assert!(followed(), "nobody drives the run");
    // One that saw the old folder gone, and lets go of the project only now, takes nothing from what has opened since.
    left(&api, "followed-on", Some(&late));
    let here = RunOwner::of(&open, &api.calcifer);
    assert!(followed() && crate::lock(&api.calcifer.run_owners)[going.as_str()].as_ref().is_some_and(|owner| owner.same_view(&here)));
    drop((late, open, here));
    off(&api).await;
}

/// What a run had made is saved where its project is open now, once, though what saved it for the old folder has just ended there.
#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_moved_projects_result_is_saved_once() { saved_once(false).await; }

/// The same of an encrypted project. What has ended doesn't keep it from locking by itself.
#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_moved_encrypted_projects_result_is_saved_once() { saved_once(true).await; }

#[cfg(target_os = "linux")]
async fn saved_once(encrypted: bool) {
    use vault::locking_tests::{VAULT_TEST_SERIAL, clocks_off, kept_open_by, locked_and_opened, open_test_vault};
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let (api, before) = (computer(temp.path()), computer(&temp.path().join("before")));
    let vault = encrypted.then(|| open_test_vault(&api, temp.path(), "result", "one"));
    // An opening of the project in a folder that's gone, and the project open where it is now.
    let was = project(&temp.path().join("film"), vault.as_ref().map_or("saved-once", |vault| &vault.id));
    let late = RunOwner::of(&before.projects.open(&before, &was).unwrap(), &api.calcifer);
    let now = vault.as_ref().map_or_else(|| temp.path().join("moved"), |vault| vault.root.clone());
    if encrypted { std::fs::remove_dir_all(&was).unwrap() } else { std::fs::rename(&was, &now).unwrap() }
    clocks_off(&now);
    let open = api.projects.open(&api, &now).unwrap();
    let said = "what the run made";
    put(&working(&api, &now).await.unwrap().1, said).await;
    api.machines.reach("local").await.unwrap();
    let id = taken(&api, &now, None);
    let store = || RunOwner::of(&api.projects.open(&api, &now).unwrap(), &api.calcifer).store().unwrap();
    store().settle(id.as_str(), &::api::machine::Outcome { status: "succeeded".into(), outputs: vec![made(0, said)], ..Default::default() }, 1).unwrap();
    let landed = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    for _ in 0..2 { let landed = landed.clone(); crate::lock(&crate::outputs::LISTED).push((id.clone(), Box::new(move || { landed.fetch_add(1, std::sync::atomic::Ordering::Relaxed); }))); }
    crate::lock(&api.calcifer.run_owners).insert(id.to_string(), Some(late.clone()));
    api.calcifer.export(&id);
    for _ in 0..200 { if !api.calcifer.exporting(&id) { break; } tokio::time::sleep(std::time::Duration::from_millis(5)).await; }
    assert_eq!(vault.as_ref().and_then(|vault| kept_open_by(&api, vault)), None);
    drop(api.projects.store(&api, &open.id).await.unwrap());
    until(|| store().outputs_to_export(id.as_str()).unwrap().is_empty() && !api.calcifer.exporting(&id)).await;
    drop(api.projects.store(&api, &open.id).await.unwrap());
    assert_eq!((kept(&now), landed.load(std::sync::atomic::Ordering::Relaxed)), (vec![said.to_owned()], 1));
    // Its record names the file in the project's folder; of an encrypted project, none (cl-1849).
    let named = store().record(&store().run(id.as_str()).unwrap().unwrap()).unwrap().output[0].file.clone();
    assert_eq!(named.map(|file| std::fs::read_to_string(now.join(file)).unwrap()), (!encrypted).then(|| said.to_owned()));
    crate::lock(&crate::outputs::LISTED).retain(|(run, _)| *run != id);
    drop(open);
    if let Some(vault) = &vault {
        assert_eq!(kept_open_by(&api, vault), None);
        tokio::task::block_in_place(|| locked_and_opened(&api, vault));
        assert_eq!(kept(&now), [said]);
    }
    drop(late);
    before.machines.close();
    before.calcifer.close();
    off(&api).await;
}

/// The same with looks and opens by its id that go on all the while, from other threads, and a run on a machine that never answers.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_project_moved_again_and_again_stays_known() {
    let temp = tempfile::tempdir().unwrap();
    let mut at = project(&temp.path().join("film"), "moved-often");
    let api = computer(temp.path());
    vault::locking_tests::silent_machine(&api, "away", temp.path().join("away.key")).await;
    let going = asked_of(&api, &at, Some("away"));
    drop(api.projects.store(&api, at.to_str().unwrap()).await.unwrap());
    let over = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let looks: Vec<_> = (0..3).map(|_| {
        let (api, over) = (api.clone(), over.clone());
        std::thread::spawn(move || while !over.load(std::sync::atomic::Ordering::Relaxed) { indexed(&api).unwrap(); })
    }).chain((0..2).map(|_| {
        let (api, over) = (api.clone(), over.clone());
        let runtime = tokio::runtime::Handle::current();
        std::thread::spawn(move || {
            let _runtime = runtime.enter();
            while !over.load(std::sync::atomic::Ordering::Relaxed) { let _ = private_upload_root(&api, "moved-often"); }
        })
    })).collect();
    let mut lost = vec![];
    for round in 0..40 {
        let next = temp.path().join(format!("moved_{round}"));
        std::fs::rename(&at, &next).unwrap();
        at = next;
        drop(api.projects.store(&api, at.to_str().unwrap()).await.unwrap());
        for nth in 0..20 {
            // By its id, with the run that waits in it.
            let there = api.projects.store(&api, "moved-often").await.map(|store| store.run(going.as_str()).unwrap().map(|run| (run.state, run.reason))).map_err(|error| error.code.clone());
            if !matches!(&there, Ok(Some((state, _))) if *state != crate::store::State::Settled) { lost.push((round, nth, format!("{there:?}"))); }
            tokio::time::sleep(std::time::Duration::from_millis(1)).await;
        }
        if !crate::lock(&api.calcifer.drivers).contains_key(&going) { lost.push((round, 20, "nobody drives its run".into())); }
    }
    over.store(true, std::sync::atomic::Ordering::Relaxed);
    looks.into_iter().for_each(|look| look.join().unwrap());
    assert!(lost.is_empty(), "unknown after its moves {lost:?}");
    off(&api).await;
}
