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
    /// Its run's id there.
    sent: String,
    _temp: tempfile::TempDir,
}

impl Away {
    pub(super) async fn of(id: &str, media_type: &str, bytes: Vec<u8>) -> Self {
        let temp = tempfile::tempdir().unwrap();
        let root = project(&temp.path().join("film"), id);
        let api = computer(temp.path());
        Self::at(temp, api, root, media_type, bytes).await
    }

    async fn at(temp: tempfile::TempDir, api: Arc<Api>, root: PathBuf, media_type: &str, bytes: Vec<u8>) -> Self {
        let told = vault::locking_tests::silent_machine(&api, "away", temp.path().join("away.key")).await;
        let open = api.projects.open(&api, &root).unwrap();
        let (digest, sent) = Self::kept_there(&api, &open, media_type, &bytes);
        Self { api, open, told, bytes, digest, sent, _temp: temp }
    }

    /// A run of the project left `bytes` on `away`: their digest, and the run's id there.
    fn kept_there(api: &Arc<Api>, open: &Arc<Project>, media_type: &str, bytes: &[u8]) -> (String, String) {
        let digest = ::api::ids::Digest::of(bytes).to_string();
        let run = asked_of(api, &open.root, Some("away"));
        let store = RunOwner::of(open, &api.calcifer).store().unwrap();
        store.journal_write(|tx| { tx.execute("UPDATE runs SET stays = '[\"kept\"]' WHERE id = ?1", [run.as_str()])?; Ok(()) }).unwrap();
        store.mark_sent(run.as_str(), "away").unwrap();
        store.accept(run.as_str(), "away", &::api::machine::RunState { id: run.to_string(), number: 1, state: "running".into(), ..Default::default() }).unwrap();
        let kept = ::api::machine::Product { output: "kept".into(), rev: 1, length: bytes.len() as u64, digest: digest.clone(), media_type: media_type.into(), ..Default::default() };
        store.settle(run.as_str(), &::api::machine::Outcome { status: "succeeded".into(), outputs: vec![kept], ..Default::default() }, 1).unwrap();
        let sent = store.run(run.as_str()).unwrap().unwrap().sent_id().as_str().to_owned();
        drop(store);
        api.calcifer.note_stays(&run).unwrap();
        (digest, sent)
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

    /// Every read of the file gets its first byte, and then nothing more.
    fn falls_silent(&self) {
        let kept = (self.sent.clone(), "kept".to_owned());
        self.told.slow.send_modify(|slow| drop(slow.insert(kept.clone())));
        self.told.made.lock().unwrap().insert(kept, self.bytes.clone().into());
    }

    /// `name` is a box of `kind` whose one version is the file.
    fn is_of(&self, name: &str, kind: &str) {
        let files = Files::from([(kind.to_owned(), self.digest.clone())]);
        self.open.folder.update_lock(|lock| lock.asset_mut(name, kind).versions.push(Version { number: 1, files: files.clone(), ..Default::default() })).unwrap();
    }

    /// The project's boxes are `nodes`.
    async fn applied(&self, nodes: serde_json::Value) {
        let nodes = Bytes::from(serde_json::json!({"nodes": nodes}).to_string());
        let applied = apply::apply(axum::extract::State(self.api.clone()), axum::extract::Path(self.open.id.clone()), Ok(nodes)).await.unwrap().0;
        assert!(applied.errors.is_empty() && applied.conflicts.is_empty(), "{applied:?}");
    }

    pub(super) fn bytes(&self, range: std::ops::Range<usize>) -> Bytes { Bytes::copy_from_slice(&self.bytes[range]) }

    /// Something needs the file.
    pub(super) fn brings(&self) -> tokio::task::JoinHandle<Result<(), String>> {
        let (api, digest, scope) = (self.api.clone(), self.digest.clone(), self.scope());
        tokio::spawn(async move { crate::private_io::context(scope, api.calcifer.bring(&digest, "away")).await })
    }

    /// What of it has come so far.
    fn part(&self) -> Option<PathBuf> {
        let there = std::fs::read_dir(self.open.folder.dir.join(folder::RUNS)).into_iter().flatten().flatten().map(|file| file.path());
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

/// A lock ends the fetch into its project though the machine has fallen silent, and whoever asked for the file hears why.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_lock_ends_a_fetch_that_has_fallen_silent() {
    let _serial = vault::locking_tests::VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = computer(temp.path());
    let locked = vault::locking_tests::open_test_vault(&api, temp.path(), "fallen-silent", "one");
    let away = Away::at(temp, api, locked.root.clone(), "application/octet-stream", vec![7; FOUR]).await;
    let silent = away.sends();
    let one = away.brings();
    silent.send(away.bytes(0..THREE)).unwrap();
    away.came(THREE).await;
    vault::locking_tests::locked_and_opened(&away.api, &locked);
    let ended = tokio::time::timeout(std::time::Duration::from_secs(10), one).await.expect("it goes on").unwrap();
    assert_eq!(ended, Err("its project was closed".to_owned()));
    off(&away.api).await;
}

/// A box whose input or video is being fetched as its project locks hasn't failed: the file can still be had.
#[test]
fn a_lock_during_a_fetch_fails_no_box() {
    plain_tests::deep(async {
        let _serial = vault::locking_tests::VAULT_TEST_SERIAL.lock().await;
        for (kind, media_type) in [("image", "image/png"), ("video", "video/mp4")] {
            let temp = tempfile::tempdir().unwrap();
            let api = computer(temp.path());
            let locked = vault::locking_tests::open_test_vault(&api, temp.path(), &format!("waits-for-its-{kind}"), "one");
            let away = Away::at(temp, api, locked.root.clone(), media_type, vec![7; FOUR]).await;
            away.applied(serde_json::json!({"Source": {"kind": kind}})).await;
            chat_tests::make(&away.api, &away.open, serde_json::json!({"name": "made", "exact": true, "tool": "cozy/frame", "fields": {"video": "<Source>", "at": 1.0}})).await;
            away.is_of("Source", kind);
            away.falls_silent();
            let (api, project, digest) = (away.api.clone(), away.open.clone(), away.digest.clone());
            let rendered = tokio::spawn(crate::private_io::context(away.scope(), async move {
                let walk = Walk::new(&api, &project);
                let ended = match kind {
                    "image" => walk.fetching("", "made", "image", &digest, "away", None).await,
                    _ => {
                        let (lock, doc) = (project.folder.lock().unwrap(), Doc::load(&project.folder).unwrap());
                        walk.tool(&Ask::default(), &doc, &doc.stand(&lock), &lock, doc.find("made").unwrap()).await
                    }
                };
                let mut first = None;
                walk.failed_of(None, "made", "image", None, None, ended.unwrap_err(), &mut first);
                first.map(|error| error.message.clone())
            }));
            until(|| away.part().is_some()).await;
            vault::locking_tests::locks(&away.api, &locked);
            assert_eq!(rendered.await.unwrap(), None, "{kind}");
            vault::locking_tests::opened_again(&away.api, &locked);
            let now = away.api.projects.open(&away.api, &locked.root).unwrap().folder.lock().unwrap();
            assert!(now.asset("made").is_none_or(|made| made.failed.is_none()), "{kind}");
            off(&away.api).await;
        }
    });
}

/// A cut whose clip is being fetched as its project locks ends there: it isn't made without the clip.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_lock_during_a_fetch_cuts_no_film() {
    let _serial = vault::locking_tests::VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = computer(temp.path());
    let locked = vault::locking_tests::open_test_vault(&api, temp.path(), "waits-for-its-clip", "one");
    let away = Away::at(temp, api, locked.root.clone(), "video/mp4", vec![7; FOUR]).await;
    away.applied(serde_json::json!({"clip": {"kind": "video"}, "film": {"cozy/edit": {"timeline": {"tracks": [{"clips": [{"clip": "<clip>"}]}]}}}})).await;
    away.is_of("clip", "video");
    away.falls_silent();
    let (api, project, scope) = (away.api.clone(), away.open.clone(), away.scope());
    let cut = tokio::spawn(crate::private_io::context(scope, async move {
        let (lock, doc) = (project.folder.lock().unwrap(), Doc::load(&project.folder).unwrap());
        let film = doc.find("film").unwrap();
        let (pieces, skipped) = tools::pieces(&doc.assets[film].inputs, &doc.stand(&lock)[film].reads, &project.folder, &lock);
        assert_eq!((pieces.len(), skipped.len()), (1, 0));
        let without = Walk::new(&api, &project).bring_pieces("", &doc.assets[film], &pieces, &lock, &Target::default(), FsPath::new(""), "").await;
        without.map(|without| without.len()).map_err(|error| error.code.clone())
    }));
    until(|| away.part().is_some()).await;
    vault::locking_tests::locks(&away.api, &locked);
    assert_eq!(cut.await.unwrap(), Err("project_locked".into()));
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

/// A project whose box `Source` is of `kind`, its one version the file, and in which `made` makes `fields` with `tool`.
async fn read_by(id: &str, (kind, media_type, bytes): (&str, &str, Vec<u8>), tool: &str, fields: serde_json::Value) -> Away {
    let away = Away::of(id, media_type, bytes).await;
    away.told.made.lock().unwrap().insert((away.sent.clone(), "kept".to_owned()), away.bytes.clone().into());
    files_room_tests::rental(&away.api, "rental", 1, Some(64 << 30));
    chat_tests::make(&away.api, &away.open, serde_json::json!({"name": "Source", "exact": true, "kind": kind})).await;
    chat_tests::make(&away.api, &away.open, serde_json::json!({"name": "made", "exact": true, "tool": tool, "fields": fields})).await;
    let files = Files::from([(kind.to_owned(), away.digest.clone())]);
    away.open.folder.update_lock(|lock| lock.asset_mut("Source", kind).versions.push(Version { number: 1, files, ..Default::default() })).unwrap();
    away
}

impl Away {
    async fn asked(&self) {
        let ask = serde_json::json!({"names": ["made"], "on": ["rental"], "no_enhance": true});
        render(&self.api, &self.open.id, serde_json::from_value(ask).unwrap()).await.unwrap_or_else(|refused| panic!("{}", refused.0.message));
    }

    /// `made` rendered: the references of the run it was sent as or, if it's made here, its version. Err: why neither came of it.
    async fn renders(&self) -> Result<(Vec<serde_json::Value>, Option<Version>), String> {
        self.asked().await;
        let ended = async {
            loop {
                let sent = self.open.folder.walk_now().unwrap().pending.values().map(|pending| pending.run).find(|run| *run > 0);
                if let Some(run) = sent {
                    let run = RunOwner::of(&self.open, &self.api.calcifer).store().unwrap().run_by_number(run).unwrap().unwrap();
                    let payload: serde_json::Value = serde_json::from_str(run.spec.payload.unwrap().get()).unwrap();
                    return Ok((payload["prompt"]["references"].as_array().cloned().unwrap_or_default(), None));
                }
                let made = self.open.folder.lock().unwrap().asset("made").cloned().unwrap_or_default();
                if let Some(failed) = made.failed { return Err(failed.error.message.clone()); }
                if let Some(version) = made.versions.into_iter().next() { return Ok((vec![], Some(version))); }
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            }
        };
        tokio::time::timeout(std::time::Duration::from_secs(120), ended).await.unwrap_or_else(|_| panic!("nothing came of it: {:?}", self.open.jobs.board()))
    }
}

/// A render brings what it reads from the machine that has it: a box's picture, a part of a video, the video of a frame, a cut's clip.
#[test]
fn a_render_brings_what_it_reads() {
    if !strassen_media::ffmpeg_available() || !strassen_media::ffprobe_available() {
        eprintln!("Skipping what a render reads, requires ffmpeg and ffprobe.");
        return;
    }
    plain_tests::deep(async {
        let temp = tempfile::tempdir().unwrap();
        let film = temp.path().join("clip.mp4");
        video_timeline_tests::filmed(&film, "testsrc2=", 1);
        let clip = || ("video", "video/mp4", std::fs::read(&film).unwrap());

        let away = read_by("a-picture", ("image", "image/png", b"a face".to_vec()), "minimax-h3/generate", serde_json::json!({"prompt": "<Source> turns to the camera."})).await;
        let (references, _) = away.renders().await.unwrap();
        assert_eq!(references.iter().map(|reference| reference["file"].as_str().unwrap()).collect::<Vec<_>>(), [away.digest.as_str()]);
        away.whole();
        off(&away.api).await;

        for (id, prompt, whole) in [("a-part", "<Source:0-12> goes on.", 0), ("a-part-of-a-version", "Unlike <Source.1>, <Source.1:0-12> goes on.", 1)] {
            let away = read_by(id, clip(), "minimax-h3/generate", serde_json::json!({"prompt": prompt})).await;
            let (references, _) = away.renders().await.unwrap();
            let (all, parts): (Vec<_>, Vec<_>) = references.iter().partition(|reference| reference["file"] == away.digest.as_str());
            assert_eq!((all.len(), parts.len()), (whole, 1), "{references:?}");
            away.whole();
            off(&away.api).await;
        }

        for (tool, fields) in [("cozy/frame", serde_json::json!({"video": "<Source>", "at": 0.5})), ("cozy/edit", serde_json::json!({"fps": 24, "tracks": [{"clips": ["<Source>"]}]}))] {
            let away = read_by(&tool.replace('/', "-"), clip(), tool, fields).await;
            let version = away.renders().await.unwrap().1.unwrap();
            assert!(version.main().is_some() && version.without.is_empty(), "{tool}: {version:?}");
            away.whole();
            off(&away.api).await;
        }
    });
}

/// A picture that no machine has any more ends its render before anything is sent, and it's said where the picture was.
#[test]
fn a_box_isnt_sent_without_its_picture() {
    plain_tests::deep(async {
        let away = read_by("a-lost-picture", ("image", "image/png", b"a face".to_vec()), "minimax-h3/generate", serde_json::json!({"prompt": "<Source> turns to the camera."})).await;
        let store = away.api.calcifer.maintenance_store();
        let machine = store.machine("away").unwrap().unwrap();
        store.put_machine(&crate::store::MachineRow { state: ::api::calcifer::MachineState::Ended, ..machine }).unwrap();
        assert_eq!(away.renders().await.unwrap_err(), "made: <Source>'s picture was only on away, and Cozy can't get it from there.");
        assert!(RunOwner::of(&away.open, &away.api.calcifer).store().unwrap().run_by_number(2).unwrap().is_none());
        off(&away.api).await;
    });
}

/// While a render waits for a file from another machine its row says so, and stopping it ends that at once: nothing is made or failed.
#[test]
fn a_render_that_waits_for_a_file_says_so_and_stops() {
    if !strassen_media::ffmpeg_available() || !strassen_media::ffprobe_available() {
        eprintln!("Skipping a render that waits for a file, requires ffmpeg and ffprobe.");
        return;
    }
    plain_tests::deep(async {
        for (tool, fields) in [
            ("minimax-h3/generate", serde_json::json!({"prompt": "<Source> goes on."})),
            ("cozy/frame", serde_json::json!({"video": "<Source>", "at": 0.5})),
            ("cozy/edit", serde_json::json!({"fps": 24, "tracks": [{"clips": ["<Source>"]}]})),
        ] {
            let away = read_by(&tool.replace('/', "-"), ("video", "video/mp4", vec![7; FOUR]), tool, fields).await;
            away.told.slow.send_modify(|slow| drop(slow.insert((away.sent.clone(), "kept".to_owned()))));
            away.asked().await;
            until(|| away.open.jobs.board().jobs.iter().any(|job| job.why.as_deref() == Some("downloading Source from away"))).await;
            until(|| away.part().is_some()).await;
            cancelled(&away.api, &away.open, &["made".to_owned()], &[], &|name| format!("{name}: stopped")).unwrap_or_else(|refused| panic!("{}", refused.0.message));
            until(|| !*away.open.walking.lock().unwrap()).await;
            let made = away.open.folder.lock().unwrap().asset("made").cloned().unwrap_or_default();
            assert!(made.versions.is_empty() && made.failed.is_none(), "{tool}: {made:?}");
            let ended: Vec<_> = away.open.jobs.board().jobs.into_iter().map(|job| (job.asset, job.state)).collect();
            assert_eq!(ended, [("made".to_owned(), ::api::calcifer::project::JobState::Canceled)], "{tool}");
            assert!(away.open.fetching.lock().unwrap().is_empty());
            off(&away.api).await;
        }
    });
}

/// Auto sees a picture that's on another machine before it chooses its tool. If the picture can't be had, it isn't even asked.
#[test]
fn auto_sees_a_picture_from_another_machine() {
    plain_tests::deep(async {
        for ended in [false, true] {
            let away = read_by(&format!("auto-{ended}"), ("image", "image/png", b"a face".to_vec()), "cozy/auto", serde_json::json!({"prompt": "<Source> in moody neon rain."})).await;
            if ended {
                let store = away.api.calcifer.maintenance_store();
                let machine = store.machine("away").unwrap().unwrap();
                store.put_machine(&crate::store::MachineRow { state: ::api::calcifer::MachineState::Ended, ..machine }).unwrap();
            }
            away.asked().await;
            let asks = || RunOwner::of(&away.open, &away.api.calcifer).store().unwrap().run_by_number(2).unwrap();
            let failed = || away.open.folder.lock().unwrap().asset("made").and_then(|made| made.failed.as_ref().map(|failed| failed.error.message.clone()));
            until(|| asks().is_some() || failed().is_some()).await;
            if ended {
                assert_eq!((asks().is_none(), failed().as_deref()), (true, Some("made: <Source>'s picture was only on away, and Cozy can't get it from there.")));
            } else {
                let asks = asks().unwrap();
                assert!(asks.target.contains("ask"), "{}", asks.target);
                assert!(serde_json::to_string(&asks.spec).unwrap().contains(&away.digest), "it chooses without the picture");
                away.whole();
            }
            off(&away.api).await;
        }
    });
}

/// A box that waits for a picture from another machine holds up no other box for the same machine, whether Auto chooses its tool or not.
#[test]
fn a_box_that_waits_for_a_picture_holds_up_no_others() {
    plain_tests::deep(async {
        for tool in ["minimax-h3/generate", "cozy/auto"] {
            let away = read_by(&tool.replace('/', "-"), ("image", "image/png", vec![7; FOUR]), tool, serde_json::json!({"prompt": "<Source> turns to the camera."})).await;
            away.told.slow.send_modify(|slow| drop(slow.insert((away.sent.clone(), "kept".to_owned()))));
            chat_tests::make(&away.api, &away.open, serde_json::json!({"name": "other", "exact": true, "tool": "minimax-h3/generate", "fields": {"prompt": "A lit street."}})).await;
            let ask = serde_json::json!({"names": ["made", "other"], "on": ["rental"], "no_enhance": true});
            render(&away.api, &away.open.id, serde_json::from_value(ask).unwrap()).await.unwrap_or_else(|refused| panic!("{}", refused.0.message));
            until(|| away.part().is_some()).await;
            until(|| away.open.folder.walk_now().unwrap().pending.values().any(|pending| pending.asset == "other" && pending.run > 0)).await;
            assert!(away.open.jobs.board().jobs.iter().any(|job| job.why.as_deref() == Some("downloading Source from away")), "{tool}");
            off(&away.api).await;
        }
    });
}

/// The rental that a box goes to stays while the box's picture comes, and isn't kept, and paid for, while nothing of it does.
#[test]
fn a_rental_is_kept_only_while_something_comes() {
    plain_tests::deep(async {
        let away = read_by("a-rental-stays", ("image", "image/png", vec![7; FOUR]), "minimax-h3/generate", serde_json::json!({"prompt": "<Source> turns to the camera."})).await;
        let target = vault::locking_tests::silent_machine(&away.api, "target", away.open.root.join("target.key")).await;
        let kept = || target.kept.load(std::sync::atomic::Ordering::Relaxed);
        // The first two reads only ask whether it's still there.
        let (_first, _second, comes) = (away.sends(), away.sends(), away.sends());
        let ask = serde_json::json!({"names": ["made"], "on": ["target"], "no_enhance": true});
        render(&away.api, &away.open.id, serde_json::from_value(ask).unwrap()).await.unwrap_or_else(|refused| panic!("{}", refused.0.message));
        until(|| kept() == 1).await;
        for (mib, times) in [(1, 2), (2, 3)] {
            comes.send(away.bytes((mib - 1) << 20..mib << 20)).unwrap();
            until(|| kept() == times).await;
        }
        tokio::time::sleep(KEEPS * 6).await;
        assert_eq!(kept(), 3, "nothing came any more");
        off(&away.api).await;
    });
}

/// It hears so for each file the box waits for, however short, and also if Auto chooses the tool.
#[test]
fn a_rental_is_kept_for_each_file_that_comes() {
    plain_tests::deep(async {
        for tool in ["minimax-h3/generate", "cozy/auto"] {
            let away = read_by(&tool.replace('/', "-"), ("image", "image/png", vec![7; 4096]), tool, serde_json::json!({"prompt": "<Source> meets <Another>."})).await;
            let target = vault::locking_tests::silent_machine(&away.api, "target", away.open.root.join("target.key")).await;
            let (digest, sent) = Away::kept_there(&away.api, &away.open, "image/png", &[8; 4096]);
            away.told.made.lock().unwrap().insert((sent, "kept".to_owned()), Bytes::from_static(&[8; 4096]));
            chat_tests::make(&away.api, &away.open, serde_json::json!({"name": "Another", "exact": true, "kind": "image"})).await;
            let files = Files::from([("image".to_owned(), digest.clone())]);
            away.open.folder.update_lock(|lock| lock.asset_mut("Another", "image").versions.push(Version { number: 1, files, ..Default::default() })).unwrap();
            let ask = serde_json::json!({"names": ["made"], "on": ["target"], "no_enhance": true});
            render(&away.api, &away.open.id, serde_json::from_value(ask).unwrap()).await.unwrap_or_else(|refused| panic!("{}", refused.0.message));
            let here = |digest: &str| { let lock = away.open.folder.lock().unwrap(); away.open.folder.file_exists(&lock.files[digest].path) };
            until(|| here(&away.digest) && here(&digest)).await;
            assert_eq!(target.kept.load(std::sync::atomic::Ordering::Relaxed), 2, "{tool}");
            off(&away.api).await;
        }
    });
}
