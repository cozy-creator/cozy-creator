//! What a start reads of the projects it knows (cl-1549): Calcifer started on a home an earlier one left, by the steps `serve` takes
//! before its first answer.
use super::*;

/// What is opened in the folders watched, by whatever thread, as inotify says it.
#[cfg(target_os = "linux")]
pub(crate) struct Opens {
    seen: std::os::fd::OwnedFd,
    folders: std::collections::HashMap<i32, PathBuf>,
}

#[cfg(target_os = "linux")]
impl Opens {
    pub(crate) fn of(folders: &[PathBuf]) -> Self {
        use rustix::fs::inotify::{CreateFlags, WatchFlags, add_watch, init};
        let seen = init(CreateFlags::NONBLOCK | CreateFlags::CLOEXEC).unwrap();
        let folders = folders.iter().map(|folder| (add_watch(&seen, folder, WatchFlags::OPEN).unwrap(), folder.clone())).collect();
        Self { seen, folders }
    }

    /// The folders something was opened in since this was last asked.
    pub(crate) fn since(&self) -> BTreeSet<PathBuf> {
        let mut buffer = [std::mem::MaybeUninit::uninit(); 4096];
        let mut events = rustix::fs::inotify::Reader::new(&self.seen, &mut buffer);
        std::iter::from_fn(|| events.next().ok().map(|event| self.folders[&event.wd()].clone())).collect()
    }
}

async fn address() -> (tokio::net::TcpListener, String) {
    let listen = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let at = format!("http://{}/v1/projects", listen.local_addr().unwrap());
    (listen, at)
}

fn served(api: &Arc<Api>, listen: tokio::net::TcpListener) -> tokio::task::JoinHandle<()> {
    let routes = crate::project::routes(api).with_state(api.clone());
    tokio::spawn(async move { axum::serve(listen, routes).await.unwrap() })
}

/// Unencrypted projects made in `folders` as the page makes one, each with the marker its first run leaves: their ids.
pub(crate) async fn made(api: &Arc<Api>, folders: &[PathBuf]) -> Vec<String> {
    let (listen, at) = address().await;
    let serving = served(api, listen);
    let mut ids = vec![];
    for folder in folders {
        let made = reqwest::Client::new().post(&at).json(&serde_json::json!({"path": folder, "unencrypted": true})).send().await.unwrap();
        let made: serde_json::Value = made.json().await.unwrap();
        let id = made["id"].as_str().unwrap_or_else(|| panic!("no project: {made}")).to_owned();
        crate::private_io::scope_for_project(&super::super::Located::named(&id, folder)).unwrap();
        ids.push(id);
    }
    serving.abort();
    ids
}

/// Every project of `api` closed, as its stop closes them, and none still closing on a thread, as a process that ended has none.
pub(crate) fn closed(api: &Arc<Api>) {
    let until = Instant::now() + Duration::from_secs(30);
    let roots = api.calcifer.store().project_roots().unwrap();
    api.projects.close_all_open(until);
    api.projects.close_lingering(until);
    while !api.projects.now_open().is_empty() || roots.iter().any(|(_, root)| super::super::folder::closing(root)) {
        assert!(Instant::now() < until, "a project stays open");
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// `api`'s Calcifer stopped and the next one started on its home, which knows nothing of projects `ids` but what is on disk.
async fn restarted(api: Arc<Api>, base: &FsPath, ids: &[String]) -> Arc<Api> {
    api.down().await.unwrap();
    closed(&api);
    api.machines.close();
    api.calcifer.close();
    drop(api);
    KEY_ROOTS.lock().unwrap().retain(|id, _| !ids.contains(id));
    let api = locking_tests::make_api(base);
    tokio::task::block_in_place(|| adopt_live(&api));
    api.projects.claim_boot_orders(&api).await;
    api
}

const CONTEXT: &str = "answer:kept:body";

/// `said` kept in the private journal of project `id` at `root`, and the reference to it a store holds, made while the project was in `was`.
fn kept(id: &str, root: &FsPath, was: &FsPath, said: &[u8]) -> Vec<u8> {
    use base64::Engine as _;
    let object = fresh();
    fs::create_dir_all(root.join(JOURNAL_DIR)).unwrap();
    let record = PrivateRecord { project_id: id.into(), context: CONTEXT.into(), data: base64::engine::general_purpose::STANDARD.encode(said) };
    fs::write(root.join(JOURNAL_DIR).join(&object), serde_json::to_vec(&record).unwrap()).unwrap();
    let reference = ProtectedPayload { project_id: id.into(), root: was.to_owned(), context: CONTEXT.into(), object };
    [PAYLOAD_PREFIX, &serde_json::to_vec(&reference).unwrap()].concat()
}

fn read(reference: &[u8]) -> Option<Vec<u8>> { open_payload(CONTEXT, reference).unwrap() }

#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_start_opens_no_project_and_a_kept_reference_only_its_own() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let base = platform::durable::canonical(temp.path()).unwrap();
    let api = locking_tests::make_api(&base);
    let mut folders: Vec<PathBuf> = (0..30).map(|n| base.join(format!("film-{n}"))).collect();
    folders.push(base.join("drive").join("film"));
    let ids = made(&api, &folders).await;
    // One moved by hand, and opened where it is now, before the restart.
    let was = std::mem::replace(&mut folders[7], base.join("moved"));
    fs::rename(&was, &folders[7]).unwrap();
    api.projects.store(&api, folders[7].to_str().unwrap()).await.unwrap();
    let body = kept(&ids[7], &folders[7], &was, b"what the write answered");
    api.calcifer.store().write(|tx| {
        tx.execute("INSERT INTO answers (key, digest, status, content_type, body, at_ms) VALUES ('kept', 'd', 200, 'text/plain', ?1, 1)", [&body])?;
        Ok(())
    }).unwrap();

    let api = restarted(api, &base, &ids).await;
    // One whose folder's folder moved, a link left in its place: a look at it would have the index name it where it is. Moved only now,
    // as the Calcifer that had it open may look at it until it has stopped.
    fs::rename(base.join("drive"), base.join("renamed")).unwrap();
    std::os::unix::fs::symlink(base.join("renamed"), base.join("drive")).unwrap();
    let opens = Opens::of(&folders);
    let api = restarted(api, &base, &ids).await;
    assert_eq!(opens.since(), BTreeSet::new(), "the start opened these");
    let indexed: BTreeMap<_, _> = api.calcifer.store().project_roots().unwrap().into_iter().collect();
    assert_eq!(indexed.get(&ids[30]), folders.last(), "the start looked at it");
    assert_eq!(api.calcifer.store().answer("kept").unwrap().unwrap().body, b"what the write answered");
    assert_eq!(payload_root(&body).unwrap().as_ref(), Some(&folders[7]));
    assert_eq!(opens.since(), BTreeSet::from([folders[7].clone()]));

    // Looked up by whoever holds the store's writer and its every reader, it waits for no connection.
    fn reading<T>(store: &crate::store::Store, readers: usize, then: &dyn Fn() -> T) -> T {
        if readers == 0 { return then(); }
        store.read(|_| Ok(reading(store, readers - 1, then))).unwrap()
    }
    let reference = kept(&ids[3], &folders[3], &folders[3], b"another");
    let store = api.calcifer.store();
    let found = store.write(|_| Ok(reading(store, crate::store::READERS, &|| read(&reference)))).unwrap();
    assert_eq!(found.as_deref(), Some(&b"another"[..]));
}

/// A command that follows a run asks for its project by its id again and again until a restarted Calcifer answers.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_start_knows_every_project_from_its_first_answer() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let base = platform::durable::canonical(temp.path()).unwrap();
    let api = locking_tests::make_api(&base);
    let folders: Vec<PathBuf> = (0..12).map(|n| base.join(format!("film-{n}"))).collect();
    let mut ids = made(&api, &folders).await;
    // Each has work the start takes up, and the first lookup lets three go whose folders are gone.
    for (n, (id, folder)) in ids.iter().zip(&folders).enumerate() {
        let run = crate::store::NewRun {
            project: Some(id.clone()), id: crate::RunId::mint([n as u8; 12]), kind: ::api::calcifer::Kind::Call, target: "qwen4/ask".into(), hub: None,
            machine: None, pinned: false, spec: Default::default(), out_dir: crate::project::landing(folder), warnings: vec![], inputs: vec![],
            wants: Some("new:rtx-4090".into()), agreed: None, stays: vec![], batch: String::new(), job: None, task: crate::store::Task::None,
        };
        crate::store::RunStore::Project(api.projects.store(&api, id).await.unwrap()).submit("run", "d", run).unwrap();
    }
    closed(&api);
    let gone: Vec<String> = ids.drain(9..).collect();
    for folder in &folders[9..] { fs::remove_dir_all(folder).unwrap(); }

    let (listen, at) = address().await;
    let ask = |id: &String| tokio::spawn({
        let ask = reqwest::Client::new().get(format!("{at}/{id}")).send();
        async move { ask.await.unwrap().status().as_u16() }
    });
    let asked: Vec<_> = (0..4).flat_map(|_| &ids).map(|id| (id, ask(id))).collect();
    let api = restarted(api, &base, &ids).await;
    let _serving = served(&api, listen);
    crate::project::resume(&api);
    for (id, answer) in asked { assert_eq!(answer.await.unwrap(), 200, "{id}"); }
    for id in &gone { assert_eq!(ask(id).await.unwrap(), 404); }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_folder_that_isnt_the_projects_own_answers_no_reference_after_a_start() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let base = platform::durable::canonical(temp.path()).unwrap();
    let api = locking_tests::make_api(&base);
    let folders = ["film", "swapped", "with", "encrypted", "changing", "replaced"].map(|name| base.join(name));
    let ids = made(&api, &folders).await;
    let references: Vec<_> = ids.iter().zip(&folders).map(|(id, folder)| kept(id, folder, folder, id.as_bytes())).collect();
    // A copy with the same id, two folders that changed places, one encrypted since, one whose storage change isn't finished, and one with
    // a copy in its place that has an id of its own, but its marker still.
    let copy = base.join("copy");
    fs::create_dir(&copy).unwrap();
    closed(&api);
    copy_tree_at(&folders[0], &copy, FsPath::new(""), false, false).unwrap();
    let away = base.join("away");
    for (from, to) in [(&folders[1], &away), (&folders[2], &folders[1]), (&away, &folders[2])] { fs::rename(from, to).unwrap(); }
    Keybag::create(&ids[3], SecretString::from("encrypted since".to_owned())).unwrap().keybag.save(&folders[3].join(KEYBAG_FILE)).unwrap();
    fs::write(receipt_path(&folders[4]), b"{}").unwrap();
    rusqlite::Connection::open(folders[5].join(super::super::db::DB)).unwrap().execute("UPDATE meta SET value = 'its-own' WHERE key = 'id'", []).unwrap();

    let _api = restarted(api, &base, &ids).await;
    let found = || references.iter().map(|reference| read(reference)).collect::<Vec<_>>();
    assert_eq!(found(), [Some(ids[0].as_bytes().to_vec()), None, None, None, None, None]);
    assert_eq!(plain_project_id(&folders[5]).as_deref(), Some("its-own"));
    assert_eq!(payload_root(&references[0]).unwrap(), Some(folders[0].clone()), "the copy isn't it");
    fs::remove_file(receipt_path(&folders[4])).unwrap();
    assert_eq!(found()[4].as_deref(), Some(ids[4].as_bytes()), "found once its storage change is finished");
}

/// Waits for what a background pass does.
pub(in crate::project) async fn until(what: &str, done: impl Fn() -> bool) {
    for _ in 0..500 {
        if done() { return; }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("never {what}");
}

/// Encrypted, a project is found by its code before it's opened again, after the next start too. Opening it keeps the code.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_encrypted_project_keeps_its_code() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let base = platform::durable::canonical(temp.path()).unwrap();
    let (root, view) = (base.join("film"), base.join("view"));
    let api = locking_tests::make_api(&base);
    let id = made(&api, std::slice::from_ref(&root)).await.remove(0);
    let (project, created, _) = tokio::task::block_in_place(|| first_keys(&api, &root, SecretString::from("a passphrase of some length".to_owned()))).unwrap();
    let code = project.code.clone();
    assert_ne!(code, super::super::code::derived(&id));
    drop(project);
    closed(&api);
    fs::create_dir(&view).unwrap();
    fs::copy(root.join(super::super::db::DB), view.join(super::super::db::DB)).unwrap();
    fs::remove_dir_all(&root).unwrap();
    fs::create_dir_all(root.join(BACKING)).unwrap();
    created.keybag.save(&root.join(KEYBAG_FILE)).unwrap();
    index_encrypted(&api, &root);
    let found = |api: &Api| super::super::known(api, &code).map(|known| (known.id, known.path)).unwrap();
    assert_eq!(found(&api), (id.clone(), root.clone()));
    let api = restarted(api, &base, std::slice::from_ref(&id)).await;
    assert_eq!(found(&api), (id.clone(), root.clone()));

    let _cleanup = locking_tests::CleanupRoot { id: id.clone(), root: root.clone(), views: api.machines.hubs.home().vault_views().unwrap() };
    locking_tests::clocks_off(&root);
    locking_tests::hold(&api, &root, &view, created.keybag, created.secret);
    assert_eq!(tokio::task::block_in_place(|| api.projects.open(&api, &root)).unwrap().code, code);
    assert_eq!(Keybag::load(&root.join(KEYBAG_FILE)).unwrap().info().code, code);
    let kept: String = rusqlite::Connection::open(view.join(super::super::db::DB)).unwrap().query_row("SELECT value FROM meta WHERE key = 'code'", [], |row| row.get(0)).unwrap();
    assert_eq!(kept, code);
}

/// A copy that's encrypted before anything opened it has an id and a code of its own.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_encrypted_copy_has_its_own_id_and_code() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let base = platform::durable::canonical(temp.path()).unwrap();
    let (root, copy) = (base.join("film"), base.join("film copy"));
    let api = locking_tests::make_api(&base);
    let id = made(&api, std::slice::from_ref(&root)).await.remove(0);
    let code = super::super::known(&api, &id).unwrap().code;
    closed(&api);
    fs::create_dir(&copy).unwrap();
    fs::copy(root.join(super::super::db::DB), copy.join(super::super::db::DB)).unwrap();
    let (project, created, _) = tokio::task::block_in_place(|| first_keys(&api, &copy, SecretString::from("a passphrase of some length".to_owned()))).unwrap();
    let own = created.keybag.info();
    assert_eq!((&own.project_id, &own.code), (&project.id, &project.code));
    assert!(own.project_id != id && own.code != code, "{} {}", own.project_id, own.code);
    assert_eq!([&own.code, &code].map(|code| super::super::known(&api, code).unwrap().path), [copy, root]);
}
