//! A file that stayed on a machine, brought here as something needs it (`Calcifer::bring`).
use super::*;
use super::copied_tests::{asked_of, computer, off, project, until};
use bytes::Bytes;
use tokio::sync::mpsc::UnboundedSender;

/// An open project, and a file of it that stayed on the machine `away`.
pub(super) struct Away {
    pub(super) api: Arc<Api>,
    pub(super) open: Arc<Project>,
    told: Arc<crate::compute_machine::tests::Told>,
    bytes: Vec<u8>,
    pub(super) digest: String,
    _temp: tempfile::TempDir,
}

impl Away {
    pub(super) async fn of(id: &str, media_type: &str, bytes: Vec<u8>) -> Self {
        let temp = tempfile::tempdir().unwrap();
        let root = project(&temp.path().join("film"), id);
        let api = computer(temp.path());
        let told = vault::locking_tests::silent_machine(&api, "away", temp.path().join("away.key")).await;
        let open = api.projects.open(&api, &root).unwrap();
        let digest = ::api::ids::Digest::of(&bytes).to_string();
        let run = asked_of(&api, &root, Some("away"));
        let store = RunOwner::of(&open, &api.calcifer).store().unwrap();
        store.journal_write(|tx| { tx.execute("UPDATE runs SET stays = '[\"kept\"]' WHERE id = ?1", [run.as_str()])?; Ok(()) }).unwrap();
        store.mark_sent(run.as_str(), "away").unwrap();
        store.accept(run.as_str(), "away", &::api::machine::RunState { id: run.to_string(), number: 1, state: "running".into(), ..Default::default() }).unwrap();
        let kept = ::api::machine::Product { output: "kept".into(), rev: 1, length: bytes.len() as u64, digest: digest.clone(), media_type: media_type.into(), ..Default::default() };
        store.settle(run.as_str(), &::api::machine::Outcome { status: "succeeded".into(), outputs: vec![kept], ..Default::default() }, 1).unwrap();
        drop(store);
        api.calcifer.note_stays(&run).unwrap();
        Self { api, open, told, bytes, digest, _temp: temp }
    }

    /// Four MiB without a zero byte, so that a hole shows.
    async fn large(id: &str) -> Self {
        Self::of(id, "application/octet-stream", (0..4_usize << 20).map(|at| (at % 251) as u8 + 1).collect()).await
    }

    fn scope(&self) -> Option<crate::private_io::Scope> { crate::private_io::of_output(&landing(&self.open.root)).unwrap() }

    /// The machine's answer to the next read of the file.
    pub(super) fn sends(&self) -> UnboundedSender<Bytes> {
        let (send, sent) = tokio::sync::mpsc::unbounded_channel();
        self.told.sends.lock().unwrap().push_back((self.bytes.len() as u64, sent));
        send
    }

    pub(super) fn bytes(&self, range: std::ops::Range<usize>) -> Bytes { Bytes::copy_from_slice(&self.bytes[range]) }

    /// Something needs the file.
    pub(super) fn brings(&self) -> tokio::task::JoinHandle<Result<(), String>> {
        let (api, digest, scope) = (self.api.clone(), self.digest.clone(), self.scope());
        tokio::spawn(async move { crate::private_io::context(scope, api.calcifer.bring(&digest, "away")).await })
    }

    /// What of it has come so far.
    fn part(&self) -> Option<PathBuf> {
        let there = std::fs::read_dir(landing(&self.open.root)).into_iter().flatten().flatten().map(|file| file.path());
        there.into_iter().find(|path| path.extension().is_some_and(|end| end == "part"))
    }

    async fn came(&self, length: usize) { until(|| self.part().is_some_and(|part| std::fs::metadata(part).is_ok_and(|file| file.len() == length as u64))).await }

    /// The project has the file, whole.
    #[track_caller]
    fn whole(&self) {
        let lock = self.open.folder.lock().unwrap();
        let here = std::fs::read(self.open.folder.path(&lock.files[&self.digest].path).unwrap()).unwrap();
        assert!(here == self.bytes, "{} of {} bytes, {} of them zero", here.len(), self.bytes.len(), here.iter().filter(|byte| **byte == 0).count());
    }
}

const THREE: usize = 3 << 20;
const FOUR: usize = 4 << 20;

/// Needed twice at once, it's fetched once: whoever comes second waits, and takes what the first one brought. Two of them would write into one
/// `.part`, and one that broke off would leave a hole in it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_file_needed_twice_at_once_is_fetched_once() {
    let away = Away::large("needed-twice").await;
    let (first, second) = (away.sends(), away.sends());
    let one = away.brings();
    first.send(away.bytes(0..THREE)).unwrap();
    away.came(THREE).await;
    let two = away.brings();
    // Long enough to ask for it as well.
    tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    first.send(away.bytes(THREE..FOUR)).unwrap();
    assert_eq!(one.await.unwrap(), Ok(()));
    away.whole();
    drop(second);
    assert_eq!(two.await.unwrap(), Ok(()));
    away.whole();
    assert_eq!(away.told.sends.lock().unwrap().len(), 1, "it was asked for once");
    off(&away.api).await;
}

/// If the first one breaks off, whoever waited for it fetches the file.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_file_whose_fetch_broke_off_is_fetched_by_who_waited() {
    let away = Away::large("broke-off").await;
    let (first, second) = (away.sends(), away.sends());
    let one = away.brings();
    first.send(away.bytes(0..THREE)).unwrap();
    away.came(THREE).await;
    let two = away.brings();
    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    one.abort();
    second.send(away.bytes(0..FOUR)).unwrap();
    assert_eq!(two.await.unwrap(), Ok(()));
    away.whole();
    off(&away.api).await;
}

/// A file is finished only if it holds the right bytes itself. Here something else writes into it as it comes, though all of it came right: it's
/// fetched again.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_file_is_finished_by_what_it_holds() {
    let away = Away::large("what-it-holds").await;
    let (first, second) = (away.sends(), away.sends());
    let one = away.brings();
    first.send(away.bytes(0..THREE)).unwrap();
    away.came(THREE).await;
    std::fs::File::create(away.part().unwrap()).unwrap();
    first.send(away.bytes(THREE..FOUR)).unwrap();
    second.send(away.bytes(0..FOUR)).unwrap();
    assert_eq!(one.await.unwrap(), Ok(()));
    away.whole();
    off(&away.api).await;
}

/// Its row in the machine's queue goes with it, whether it's here or broke off, and who found it there hears so (cl-1761). Here it began to come
/// as its run still went, and is over before anybody looks at it again.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_result_that_is_over_leaves_the_queue() {
    for breaks in [false, true] {
        let away = Away::large(&format!("leaves-the-queue-{breaks}")).await;
        let state = |state: &str| RunOwner::of(&away.open, &away.api.calcifer).store().unwrap()
            .journal_write(|tx| { tx.execute("UPDATE runs SET state = ?1", [state])?; Ok(()) }).unwrap();
        let rows = || away.api.calcifer.operations_with("away", &[away.open.id.clone()]).len();
        let sends = away.sends();
        state("accepted");
        let one = away.brings();
        sends.send(away.bytes(0..THREE)).unwrap();
        away.came(THREE).await;
        assert_eq!(rows(), 0, "its run says what it does");
        state("settled");
        assert_eq!(rows(), 1);
        let mut changes = away.api.calcifer.machines_changed();
        changes.borrow_and_update();
        if breaks {
            one.abort();
            assert!(one.await.unwrap_err().is_cancelled());
        } else {
            sends.send(away.bytes(THREE..FOUR)).unwrap();
            assert_eq!(one.await.unwrap(), Ok(()));
        }
        assert_eq!((rows(), changes.has_changed().unwrap()), (0, true));
        off(&away.api).await;
    }
}

/// What reads a file that stays elsewhere takes its name, then has it fetched: it lands under that name.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_file_that_stays_has_the_name_it_lands_under() {
    let away = Away::of("the-name-it-lands-under", "video/mp4", b"the finished video".to_vec()).await;
    away.sends().send(away.bytes(0..away.bytes.len())).unwrap();
    let noted = away.open.folder.lock().unwrap().files[&away.digest].clone();
    assert_eq!((noted.media(), noted.stays(), away.open.folder.file_exists(&noted.path)), (Some("video"), true, false));
    assert_eq!(away.brings().await.unwrap(), Ok(()));
    away.whole();
    assert!(away.open.folder.file_exists(&noted.path), "{}", noted.path);
    off(&away.api).await;
}

/// Named by its hash, it's found by the name it lands under, also if it was noted without its ending, as Cozy did before cl-1773.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_file_named_by_its_hash_is_found_as_it_lands() {
    let away = Away::of("found-as-it-lands", "text/plain", b"the finished picture".to_vec()).await;
    away.sends().send(away.bytes(0..away.bytes.len())).unwrap();
    away.open.folder.stays(&away.digest, "away", away.bytes.len() as u64, "").unwrap();
    let holding = Holding::new(away.api.calcifer.clone(), away.open.root.clone());
    let found = crate::private_io::context(away.scope(), holding.file(&away.digest)).await.unwrap().unwrap();
    assert!(found.extension().is_some() && std::fs::read(&found).is_ok_and(|here| here == away.bytes), "{}", found.display());
    off(&away.api).await;
}
