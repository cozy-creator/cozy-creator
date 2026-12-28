//! The render receipt is the existing keyed project response, scoped to
//! exactly the jobs accepted or joined. GET never calls the render planner.
use super::*;
use api::{calcifer::project::{Board, render_action_key}, canonical_prompt::EnhancerMode};

fn key(action: &str) -> Result<String, Refusal> {
    render_action_key(action).ok_or_else(|| {
        Refusal(Error::new(
            Kind::Usage,
            "render_action_invalid",
            "Use a short alphanumeric render action ID with dots, dashes or underscores.",
        ))
    })
}

pub(super) async fn submit(
    State(api): State<Arc<Api>>,
    Path(id): Path<String>,
    crate::api::IdempotencyKey(given): crate::api::IdempotencyKey,
    body: Result<Bytes, BytesRejection>,
) -> Result<(StatusCode, Json<Asked>), Refusal> {
    let action = given.strip_prefix("render:").unwrap_or_default();
    if key(action)? != given {
        return Err(Refusal(Error::new(
            Kind::Validation,
            "render_action_key",
            "The render action must match its Idempotency-Key.",
        )));
    }
    let request: Runs = parse(&body?)?;
    if request.names.is_empty() || !request.takes.is_empty() {
        return Err(Refusal(Error::new(
            Kind::Validation,
            "render_action_targets",
            "Name nodes and let the action assign take IDs.",
        )));
    }
    Ok((
        StatusCode::ACCEPTED,
        Json(render_scoped(&api, &id, request, Terms { receipt: true, ..Terms::default() }).await?),
    ))
}

pub(super) async fn read(
    State(api): State<Arc<Api>>,
    Path((id, action)): Path<(String, String)>,
) -> Result<Json<Asked>, Refusal> {
    let project = api.projects.get(&api, &id)?;
    let _read = vault::admit_root(&project.root).await.map_err(Refusal)?;
    project.require_view().map_err(Refusal)?;
    let held = project
        .folder
        .keyed(&key(&action)?)
        .map_err(Refusal)?
        .ok_or_else(|| {
            Refusal(Error::new(
                Kind::NotFound,
                "render_action_not_found",
                "No receipt for that action in this project.",
            ))
        })?;
    let unavailable = || {
        Refusal(
            Error::new(
                Kind::Unavailable,
                "render_receipt_unavailable",
                "The action was recorded but its receipt is unavailable. Check the project's runs before trying again.",
            )
            .next("cozy run ls"),
        )
    };
    let (status, _, bytes) = held.answer.ok_or_else(unavailable)?;
    if status != StatusCode::ACCEPTED.as_u16() {
        return Err(unavailable());
    }
    let mut answer: Asked = serde_json::from_slice(&bytes).map_err(|_| unavailable())?;
    if answer.id != project.id {
        return Err(unavailable());
    }
    project
        .folder
        .resolve_action_jobs(&mut answer.board.jobs)
        .map_err(Refusal)?;
    answer.path = project.folder.dir.clone();
    Ok(Json(answer))
}

/// Adopt one matching group in full. Never replace a requested pickup
/// with an unrelated running job or drop a requested copy.
pub(super) fn bind(ask: &mut Ask, doc: &Doc, lock: &Lock, board: &Board, walk: &folder::WalkFile, stuck: &dyn Fn(&str) -> bool, lines: &mut Vec<Said>) -> Result<Vec<String>, Error> {
    let named = |asset: &str| ask.takes.iter().any(|take| name_key(&take.asset) == name_key(asset));
    let shown = board.jobs.iter().filter(|job| open(job)).map(|job| (job.asset.as_str(), job.id.as_str()));
    let owed = going(board, walk).map(|(take, _)| (take.asset.as_str(), take.key.as_str()));
    let current: BTreeSet<&str> = shown.chain(owed).filter(|(asset, _)| named(asset)).map(|(_, id)| id).collect();
    if current.is_empty() {
        return Ok(ask.takes.iter().map(|t| t.key.clone()).collect());
    }
    let placed = ask.order.is_none();
    let group = walk.walk.asks.iter().filter(|held| held.order.is_none() && placed).find_map(|held| {
        let going: Vec<&Take> = live(held, walk).collect();
        let whole = going.len() == ask.takes.len() && current.len() == ask.takes.len() && going.iter().all(|take| current.contains(take.key.as_str()));
        let mut found = whole.then(|| answers(ask, doc, lock, going))?;
        ask.takes.iter().map(|take| found.remove(&take.key).filter(|held| held.target == take.target || takes_over(held, &take.target, stuck))).collect::<Option<Vec<_>>>()
    });
    let Some(group) = group else {
        return Err(Error::new(
            Kind::Conflict,
            "render_action_busy",
            "Some requested nodes are rendering under a different request. Inspect that work before submitting more.",
        )
        .next("cozy run ls"));
    };
    lines.extend(group.iter().map(|take| joined(take)));
    ask.takes.clear();
    Ok(group.iter().map(|take| take.key.clone()).collect())
}

fn open(job: &Job) -> bool {
    matches!(job.state, JobState::Waiting | JobState::Running)
}

/// The takes of `held` that haven't landed: those it owes, and those it sent.
fn live<'a>(held: &'a Ask, walk: &'a folder::WalkFile) -> impl Iterator<Item = &'a Take> {
    let sent = walk.pending.values().filter(|pending| pending.ask == held.id).filter_map(|pending| pending.take.as_deref());
    held.takes.iter().chain(sent)
}

/// The takes of `walk` that are going, each with its row. The walk says what is: the board is drawn from it a moment later, so a take can
/// be without a row. One whose row says it ended isn't going.
fn going<'a>(board: &'a Board, walk: &'a folder::WalkFile) -> impl Iterator<Item = (&'a Take, Option<&'a Job>)> {
    walk.walk.asks.iter().flat_map(|held| live(held, walk)).filter_map(|take| {
        let mut rows = board.jobs.iter().filter(|job| job.id == take.key).peekable();
        match rows.peek() {
            None => Some((take, None)),
            Some(_) => rows.find(|job| open(job)).map(|job| (take, Some(job))),
        }
    })
}

/// Whether two takes are of the same box, as it was then, asked the same way, and read the same takes. `b`, with no seed asked, renders with
/// `own`, as `a` may be doing already: a retry names its seed (cl-1573).
fn same(a: &Take, b: &Take, own: Option<u64>) -> bool {
    let rewriter = |take: &Take| take.rewriter.as_deref().map(EnhancerMode::parse_lenient);
    a.asset == b.asset
        && a.asked_as == b.asked_as
        && a.reads == b.reads
        && a.approve == b.approve
        && a.pickup == b.pickup
        && a.chat == b.chat
        && (a.seed == b.seed || b.seed.is_none() && a.seed == own)
        && rewriter(a) == rewriter(b)
        && a.no_enhance == b.no_enhance
        && a.target_video_shot() == b.target_video_shot()
        && a.video_shots_scope == b.video_shots_scope
        && a.character_look == b.character_look
}

/// Those of `going` that are what a take of `ask` asks for, by that take's key. Says too what each take of `ask` is to read (`Take::reads`):
/// the takes of what its box reads that are asked here, or those going that answer them. Not of a box that's approved, unless one of them
/// approves. A box nothing makes (words, a file) passes on what it reads.
pub(super) fn answers<'a>(ask: &mut Ask, doc: &Doc, lock: &Lock, mut going: Vec<&'a Take>) -> BTreeMap<String, &'a Take> {
    let mut found = BTreeMap::new();
    let mut through: Vec<BTreeSet<String>> = vec![BTreeSet::new(); doc.assets.len()];
    for &i in &doc.order {
        let reads: BTreeSet<String> = doc.upstream[i].iter().flat_map(|&read| &through[read]).cloned().collect();
        // The seed its box names, else the one it failed with.
        let tried = || lock.asset(&doc.assets[i].name)?.tried.as_ref().map(|tried| tried.seed);
        let seed = doc.inputs_of(i).get("seed").and_then(Value::as_u64).or_else(tried);
        let (mut own, mut approving) = (BTreeSet::new(), false);
        for take in ask.takes.iter_mut().filter(|take| take.asset == doc.assets[i].name) {
            take.reads.clone_from(&reads);
            approving |= take.approve;
            let held = going.iter().position(|held| same(held, take, seed)).map(|at| going.remove(at));
            own.insert(held.unwrap_or(&*take).key.clone());
            found.extend(held.map(|held| (take.key.clone(), held)));
        }
        through[i] = match (own.is_empty(), doc.assets[i].pin.is_some() && !approving) {
            (true, _) if !doc.makes(i) => reads,
            (true, _) | (false, true) => BTreeSet::new(),
            (false, false) => own,
        };
    }
    found
}

fn joined(take: &Take) -> Said {
    Said { level: NoteLevel::Info, names: vec![take.asset.clone()], message: format!("{} is rendering: joined", take.asset) }
}

/// Takes out of `ask` each take that one of `walk` already answers (`Runs::join`): of the same box, asked the same way, and rendering where
/// `ask` may go, or `stuck` where it was asked to. The ids of those.
pub(super) fn join(ask: &mut Ask, doc: &Doc, lock: &Lock, board: &Board, walk: &folder::WalkFile, stuck: &dyn Fn(&str) -> bool, lines: &mut Vec<Said>) -> Vec<String> {
    let free = |held: &Take, job| goes(job, &held.target, &ask.target) || takes_over(held, &ask.target, stuck);
    let going: Vec<&Take> = going(board, walk).filter(|(held, job)| free(held, *job)).map(|(held, _)| held).collect();
    let (found, mut ids) = (answers(ask, doc, lock, going), vec![]);
    ask.takes.retain(|take| {
        let Some(held) = found.get(&take.key) else { return true };
        lines.push(joined(held));
        ids.push(held.key.clone());
        false
    });
    ids
}

/// The joined `takes` not sent yet, and what their render brings up, go where `asked` says from now on (cl-1676). An `asked` that names no
/// machine leaves them where they were asked to go, and one bound for a new rental stays with it. The renders that go elsewhere, each with
/// its takes that stay.
pub(super) fn moves(owed: &mut folder::Owed, takes: &[String], asked: &Target) -> BTreeMap<String, BTreeSet<String>> {
    let mut moved = BTreeMap::new();
    for held in owed.asks.iter_mut().filter(|_| names(asked)) {
        let (go, stay): (Vec<&mut Take>, Vec<&mut Take>) =
            held.takes.iter_mut().partition(|take| takes.contains(&take.key) && take.target != *asked && !rents(&take.target));
        if go.is_empty() {
            continue;
        }
        moved.insert(held.id.clone(), stay.into_iter().map(|take| take.key.clone()).collect());
        go.into_iter().for_each(|take| take.target.clone_from(asked));
        held.target.clone_from(asked);
    }
    moved
}

fn rents(target: &Target) -> bool {
    target.on.iter().any(|on| matches!(on, On::New(_)))
}

/// Whether `asked` says itself where it may go, on machines there are already.
fn names(asked: &Target) -> bool {
    !asked.any && !rents(asked)
}

/// Whether `held`, none of whose machines can run it, goes where `asked` names instead.
fn takes_over(held: &Take, asked: &Target, stuck: &dyn Fn(&str) -> bool) -> bool {
    names(asked) && !rents(&held.target) && held.target.hub == asked.hub && stuck(&held.key)
}

/// Whether `job`, asked to go to `held`, is where `asked` may go too: on a machine it names, or bound for only those.
fn goes(job: Option<&Job>, held: &Target, asked: &Target) -> bool {
    let named = |machine: &str| asked.on.iter().any(|on| matches!(on, On::Machine(name) if name.eq_ignore_ascii_case(machine)));
    held.hub == asked.hub
        && (asked.any || asked.on.contains(&On::Any)
            || match job.and_then(|job| job.machine.as_deref()) {
                Some(machine) => named(machine),
                None => !held.any && held.on.iter().all(|on| matches!(on, On::Machine(name) if named(name))),
            })
}

pub(super) fn scope(board: &mut Board, ids: Option<&[String]>) {
    if let Some(ids) = ids {
        board.jobs.retain(|job| ids.contains(&job.id));
        board.ahead.clear();
        board.errors.clear();
        board.said.clear();
        board.ended = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shots(count: usize) -> Ask {
        Ask {
            digest: "same".into(),
            takes: (0..count)
                .map(|i| Take {
                    key: format!("key{i}"),
                    asset: "shot".into(),
                    asked_as: "same".into(),
                    ..Take::default()
                })
                .collect(),
            ..Ask::default()
        }
    }

    fn boxes() -> Doc {
        let boxes = ["shot", "another"].map(|name| super::super::written::Boxed { id: name.into(), name: name.into(), fields: vec![("node_kind".into(), json!("video"))], at: None });
        let written = super::super::written::Written { boxes: boxes.into(), ..Default::default() };
        Doc::of(&Folder::at(std::path::Path::new("boxes")), &written, &Lock::default()).unwrap()
    }

    /// What a project owes with `ask` going: its takes not sent yet, or all of them sent.
    fn owed(mut ask: Ask, sent: bool) -> folder::WalkFile {
        ask.id = "ask".into();
        let mut walk = folder::WalkFile::default();
        if sent {
            for take in std::mem::take(&mut ask.takes) {
                let pending = json!({"ask": "ask", "asset": take.asset, "version": folder::Version::default(), "run": 1, "take": take, "target": take.target});
                walk.pending.insert(take.key.clone(), serde_json::from_value(pending).unwrap());
            }
        }
        walk.walk.asks.push(ask);
        walk
    }

    #[test]
    fn action_join_requires_the_same_box_and_copy_count() {
        let mut board = Board::default();
        let current = shots(2);
        for take in &current.takes {
            board.jobs.push(Job {
                id: take.key.clone(),
                asset: take.asset.clone(),
                ..Default::default()
            });
        }
        let mut changed = shots(2);
        changed.takes[1].asked_as = "changed".into();
        let mut span = shots(2);
        span.takes[0].video_span = Some("span-a".into());
        let mut look = shots(2);
        look.takes[0].character_look = Some("winter".into());
        for sent in [false, true] {
            let walk = owed(current.clone(), sent);
            for mut other in [shots(1), shots(3), changed.clone(), span.clone(), look.clone()] {
                let count = other.takes.len();
                assert_eq!(bind(&mut other, &boxes(), &Lock::default(), &board, &walk, &|_| false, &mut vec![]).unwrap_err().code, "render_action_busy");
                assert_eq!(other.takes.len(), count);
            }
            let mut same = shots(2);
            assert_eq!(bind(&mut same, &boxes(), &Lock::default(), &board, &walk, &|_| false, &mut vec![]).unwrap(), ["key0", "key1"]);
            assert!(same.takes.is_empty());
        }

        // A retry names the seed its box failed with last, which a render with none goes on with: that one is joined, no other.
        let mut lock = Lock::default();
        lock.asset_mut("shot", "video").tried = Some(folder::Tried { inputs: "failed".into(), seed: 7 });
        board.jobs.truncate(1);
        for (seed, joins) in [(7, true), (8, false)] {
            let mut retry = shots(1);
            retry.takes[0].seed = Some(seed);
            let walk = owed(retry, true);
            assert_eq!(bind(&mut shots(1), &boxes(), &lock, &board, &walk, &|_| false, &mut vec![]).is_ok(), joins);
            assert_eq!(join(&mut shots(1), &boxes(), &lock, &board, &walk, &|_| false, &mut vec![]).len() == 1, joins);
        }
    }

    /// `cozy render` joins a take that is what it asks for, where it may go; anything else is a new take.
    #[test]
    fn a_render_joins_only_a_take_that_is_what_it_asks_for() {
        let on = |names: &[&str]| Target { on: names.iter().map(|name| On::Machine((*name).into())).collect(), ..Target::default() };
        let any = Target { any: true, ..on(&["aresh", "valen"]) };
        let to = |target: &Target, count: usize| {
            let mut ask = Ask { target: target.clone(), ..shots(count) };
            ask.takes.iter_mut().for_each(|take| take.target = target.clone());
            ask
        };
        let going = |machine: Option<&str>| Board {
            jobs: vec![Job { id: "key0".into(), asset: "shot".into(), state: JobState::Running, machine: machine.map(str::to_owned), ..Job::default() }],
            ..Board::default()
        };
        let asks = |held: &Target, machine: Option<&str>, target: Target, change: &dyn Fn(&mut Ask)| {
            let (active, mut ask) = (to(held, 1), to(&target, 1));
            ask.takes[0].key = "new".into();
            change(&mut ask);
            let ids = join(&mut ask, &boxes(), &Lock::default(), &going(machine), &owed(active, machine.is_some()), &|_| false, &mut vec![]);
            (ids, ask.takes.len())
        };
        let (joined, alone) = ((vec!["key0".to_owned()], 0), (vec![], 1));
        let same: &dyn Fn(&mut Ask) = &|_| {};

        assert_eq!(asks(&any, Some("aresh"), any.clone(), same), joined);
        let changes: [&dyn Fn(&mut Ask); 5] = [
            &|ask| ask.takes[0].asked_as = "the prompt was edited since".into(),
            &|ask| ask.takes[0].seed = Some(7),
            &|ask| ask.takes[0].rewriter = Some("native".into()),
            &|ask| ask.takes[0].no_enhance = true,
            &|ask| ask.takes[0].asset = "another".into(),
        ];
        for change in changes {
            assert_eq!(asks(&any, Some("aresh"), any.clone(), change), alone);
        }
        // `--on`: a take on a machine it names, or bound for only those, and never one to rent.
        assert_eq!(asks(&any, Some("Aresh"), on(&["aresh"]), same), joined);
        assert_eq!(asks(&any, Some("valen"), on(&["aresh"]), same), alone);
        assert_eq!(asks(&on(&["aresh"]), None, on(&["aresh"]), same), joined);
        assert_eq!(asks(&any, None, on(&["aresh"]), same), alone);
        assert_eq!(asks(&any, Some("aresh"), Target { on: vec![On::New("rtx-4090".into())], ..Target::default() }, same), alone);
        assert_eq!(asks(&on(&["aresh"]), Some("aresh"), Target { on: vec![On::Any], ..Target::default() }, same), joined);
        assert_eq!(asks(&any, Some("aresh"), any.clone(), &|ask| ask.takes[0].rewriter = Some("no-such".into())), alone);

        // Joined and not sent, it goes where the new one says, and so does what its render brings up; the other take of that render doesn't.
        let rents = Target { on: vec![On::New("rtx-4090".into())], ..Target::default() };
        for (held, asked, goes) in [(on(&["aresh"]), on(&["aresh", "valen"]), true), (on(&["aresh"]), any.clone(), false), (rents, Target { on: vec![On::Any], ..Target::default() }, false)] {
            let mut walk = owed(to(&held, 2), false).walk;
            let moved = moves(&mut walk, &["key0".into()], &asked);
            assert_eq!(moved, if goes { BTreeMap::from([("ask".into(), BTreeSet::from(["key1".into()]))]) } else { BTreeMap::new() });
            let now = if goes { &asked } else { &held };
            assert_eq!(["key0", "brought up", "key1"].map(|key| walk.asks[0].goes(key)), [now, now, &held]);
        }

        // None of its machines can run it: an ask that names others takes it over, one for a new rental doesn't, nor is one bound for a new
        // rental taken over while it waits for another that's stuck.
        let (new, valen, aresh) = (Target { on: vec![On::New("rtx-4090".into())], ..Target::default() }, on(&["valen"]), on(&["aresh"]));
        for (held, asked, stuck, takes) in [(&aresh, &valen, true, true), (&aresh, &valen, false, false), (&aresh, &new, true, false), (&new, &valen, true, false)] {
            let walk = owed(to(held, 1), false);
            assert_eq!(join(&mut to(asked, 1), &boxes(), &Lock::default(), &going(None), &walk, &|_| stuck, &mut vec![]).len() == 1, takes);
            assert_eq!(bind(&mut to(asked, 1), &boxes(), &Lock::default(), &going(None), &walk, &|_| stuck, &mut vec![]).is_ok(), takes);
        }

        // Two asked and one going: that one, and one more.
        let mut two = to(&any, 2);
        (two.takes[0].key, two.takes[1].key) = ("new-0".into(), "new-1".into());
        assert_eq!(join(&mut two, &boxes(), &Lock::default(), &going(None), &owed(to(&any, 1), false), &|_| false, &mut vec![]), ["key0"]);
        assert_eq!(two.takes.len(), 1);
    }

    #[test]
    fn receipt_never_exposes_unrelated_jobs_or_speculative_work() {
        let mut board = Board::default();
        board.jobs.push(Job {
            id: "first".into(),
            ..Default::default()
        });
        board.jobs.push(Job {
            id: "unrelated".into(),
            ..Default::default()
        });
        board.ended = Some(Default::default());
        scope(&mut board, Some(&["first".into()]));
        assert_eq!(board.jobs.len(), 1);
        assert_eq!(board.jobs[0].id, "first");
        assert!(board.ended.is_none());
    }

    #[test]
    fn reopened_project_resolves_action_job_without_keep_board_and_after_rename() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join(db::DB);
        db::create(&db_path, &db::Stored::default(), &[], &[]).unwrap();
        db::set_identity(&mut db::open(&db_path).unwrap(), &db_path, "proj-reopen", "Reopen", None).unwrap();

        // Register render-job:J1, J2, J3 in meta, then persist J1 and J3 immediately without calling keep_board().
        {
            let folder = Folder::at(dir.path());
            let conn = db::open(&db_path).unwrap();
            db::set_meta(&conn, &db_path, "render-job:J1", Some("")).unwrap();
            db::set_meta(&conn, &db_path, "render-job:J2", Some("")).unwrap();
            db::set_meta(&conn, &db_path, "render-job:J3", Some("")).unwrap();
            drop(conn);

            let j1_done = Job {
                id: "J1".into(),
                asset: "shot_1".into(),
                state: JobState::Done,
                noun: "take".into(),
                number: Some(1),
                path: Some("files/shot_1.mp4".into()),
                run: Some(42),
                ..Job::default()
            };
            folder.keep_action_job(&j1_done).unwrap();

            // J3 failed with no version written to lock.assets — only keep_action_job persisted it.
            let j3_failed = Job {
                id: "J3".into(),
                asset: "shot_3".into(),
                state: JobState::Failed,
                noun: "take".into(),
                why: Some("out of memory".into()),
                ..Job::default()
            };
            folder.keep_action_job(&j3_failed).unwrap();

            // Simulate a mid-render rename of shot_1 -> hero_shot where J1 and J2 landed in lock.assets under the new name.
            let hex = "0000000000000000000000000000000000000000000000000000000000000001";
            let expected_path = format!("files/{hex}.mp4");
            std::fs::create_dir_all(dir.path().join("files")).unwrap();
            std::fs::write(dir.path().join(&expected_path), b"video").unwrap();
            folder
                .update_lock(|lock| {
                    let sha = format!("sha256:{hex}");
                    lock.files.insert(
                        sha.clone(),
                        folder::File {
                            sha256: sha.clone(),
                            ext: ".mp4".into(),
                            path: expected_path.clone(),
                            here: true,
                            ..Default::default()
                        },
                    );
                    let asset = lock.asset_mut("hero_shot", "video");
                    asset.versions.push(Version {
                        id: "J1".into(),
                        number: 1,
                        run: Some(42),
                        execution_ms: 1500,
                        files: folder::Files::from([("video".into(), sha.clone())]),
                        ..Default::default()
                    });
                    asset.versions.push(Version {
                        id: "J2".into(),
                        number: 2,
                        run: Some(43),
                        execution_ms: 2100,
                        files: folder::Files::from([("video".into(), sha)]),
                        ..Default::default()
                    });
                })
                .unwrap();
        }

        // Reopen a fresh Folder handle (simulating Calcifer restart without keep_board ever running).
        let reopened = Folder::at(dir.path());
        let mut jobs = vec![
            Job {
                id: "J1".into(),
                asset: "shot_1".into(),
                state: JobState::Waiting,
                ..Job::default()
            },
            Job {
                id: "J2".into(),
                asset: "shot_1".into(),
                state: JobState::Running,
                ..Job::default()
            },
            Job {
                id: "J3".into(),
                asset: "shot_3".into(),
                state: JobState::Running,
                ..Job::default()
            },
        ];
        reopened.resolve_action_jobs(&mut jobs).unwrap();

        // J1 resolved from persisted render-job:J1 AND updated its asset name after rename.
        assert_eq!(jobs[0].state, JobState::Done);
        assert_eq!(jobs[0].asset, "hero_shot");
        assert_eq!(jobs[0].number, Some(1));
        assert_eq!(jobs[0].run, Some(42));

        // J2 (never passed through keep_board or keep_action_job) recovered from lock.assets across the rename.
        assert_eq!(jobs[1].state, JobState::Done);
        assert_eq!(jobs[1].asset, "hero_shot");
        assert_eq!(jobs[1].number, Some(2));
        assert_eq!(jobs[1].run, Some(43));
        assert_eq!(
            jobs[1].path.as_deref(),
            Some("files/0000000000000000000000000000000000000000000000000000000000000001.mp4")
        );
        assert_eq!(jobs[1].took_ms, Some(2100));

        // J3 resolved its Failed state directly from keep_action_job without keep_board ever running.
        assert_eq!(jobs[2].state, JobState::Failed);
        assert_eq!(jobs[2].why.as_deref(), Some("out of memory"));
    }
}
