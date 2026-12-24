//! The render receipt is the existing keyed project response, scoped to
//! exactly the jobs accepted or joined. GET never calls the render planner.
use super::*;
use api::calcifer::project::{Board, render_action_key};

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
        Json(render_scoped(&api, &id, request, true).await?),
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
pub(super) fn bind(
    ask: &mut Ask,
    board: &Board,
    active: &[Ask],
    lines: &mut Vec<Said>,
) -> Result<Vec<String>, Error> {
    let current: Vec<_> = board
        .jobs
        .iter()
        .filter(|job| {
            matches!(job.state, JobState::Waiting | JobState::Running)
                && ask
                    .takes
                    .iter()
                    .any(|take| name_key(&take.asset) == name_key(&job.asset))
        })
        .collect();
    if current.is_empty() {
        return Ok(ask.takes.iter().map(|t| t.key.clone()).collect());
    }
    let matches = active.iter().find(|held| {
        held.digest == ask.digest
            && held.order.is_none()
            && ask.order.is_none()
            && held.takes.len() == ask.takes.len()
            && current.len() == ask.takes.len()
            && held.takes.iter().zip(&ask.takes).all(|(a, b)| {
                same(a, b)
                    && a.target == b.target
                    && current.iter().any(|j| j.id == a.key)
            })
    });
    let Some(held) = matches else {
        return Err(Error::new(
            Kind::Conflict,
            "render_action_busy",
            "Some requested nodes are rendering under a different request. Inspect that work before submitting more.",
        )
        .next("cozy run ls"));
    };
    lines.extend(held.takes.iter().map(joined));
    ask.takes.clear();
    Ok(held.takes.iter().map(|t| t.key.clone()).collect())
}

/// Whether two takes of the same project are asked the same way.
fn same(a: &Take, b: &Take) -> bool {
    a.asset == b.asset
        && a.approve == b.approve
        && a.pickup == b.pickup
        && a.chat == b.chat
        && a.seed == b.seed
        && a.rewriter == b.rewriter
        && a.no_enhance == b.no_enhance
        && a.verify_plan == b.verify_plan
}

fn joined(take: &Take) -> Said {
    Said { level: NoteLevel::Info, names: vec![take.asset.clone()], message: format!("{} is rendering: joined", take.asset) }
}

/// Takes out of `ask` each take that one going already answers (`Runs::join`): asked of the same project, the same way, and rendering
/// where `ask` may go. The ids of those.
pub(super) fn join(ask: &mut Ask, board: &Board, active: &[Ask], lines: &mut Vec<Said>) -> Vec<String> {
    let target = ask.target.clone();
    let mut going: Vec<&Take> = active
        .iter()
        .filter(|held| held.digest == ask.digest)
        .flat_map(|held| &held.takes)
        .filter(|held| {
            board.jobs.iter().any(|job| {
                job.id == held.key
                    && matches!(job.state, JobState::Waiting | JobState::Running)
                    && goes(job, &held.target, &target)
            })
        })
        .collect();
    let mut ids = vec![];
    ask.takes.retain(|take| {
        let Some(at) = going.iter().position(|held| same(held, take)) else {
            return true;
        };
        let held = going.remove(at);
        lines.push(joined(held));
        ids.push(held.key.clone());
        false
    });
    ids
}

/// Whether `job`, asked to go to `held`, is where `asked` may go too: on a machine it names, or bound for only those.
fn goes(job: &Job, held: &Target, asked: &Target) -> bool {
    let named = |machine: &str| asked.on.iter().any(|on| matches!(on, On::Machine(name) if name.eq_ignore_ascii_case(machine)));
    held.hub == asked.hub
        && (asked.any
            || match job.machine.as_deref() {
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
                    target: Target::default(),
                    approve: false,
                    pickup: None,
                    chat: None,
                    seed: None,
                    rewriter: None,
                    no_enhance: false,
                    verify_plan: false,
                })
                .collect(),
            ..Ask::default()
        }
    }

    #[test]
    fn action_join_requires_the_same_snapshot_and_copy_count() {
        let mut board = Board::default();
        let current = shots(2);
        for take in &current.takes {
            board.jobs.push(Job {
                id: take.key.clone(),
                asset: take.asset.clone(),
                ..Default::default()
            });
        }
        let active = std::slice::from_ref(&current);
        for mut other in [
            shots(1),
            shots(3),
            Ask {
                digest: "changed".into(),
                ..shots(2)
            },
        ] {
            let count = other.takes.len();
            assert_eq!(
                bind(&mut other, &board, active, &mut vec![])
                    .unwrap_err()
                    .code,
                "render_action_busy"
            );
            assert_eq!(other.takes.len(), count);
        }
        let mut same = shots(2);
        assert_eq!(
            bind(&mut same, &board, active, &mut vec![]).unwrap(),
            ["key0", "key1"]
        );
        assert!(same.takes.is_empty());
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
            let ids = join(&mut ask, &going(machine), std::slice::from_ref(&active), &mut vec![]);
            (ids, ask.takes.len())
        };
        let (joined, alone) = ((vec!["key0".to_owned()], 0), (vec![], 1));
        let same: &dyn Fn(&mut Ask) = &|_| {};

        assert_eq!(asks(&any, Some("aresh"), any.clone(), same), joined);
        let changes: [&dyn Fn(&mut Ask); 5] = [
            &|ask| ask.digest = "the prompt was edited since".into(),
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
        assert_eq!(asks(&any, Some("aresh"), Target { on: vec![On::New(None)], ..Target::default() }, same), alone);

        // Two asked and one going: that one, and one more.
        let mut two = to(&any, 2);
        (two.takes[0].key, two.takes[1].key) = ("new-0".into(), "new-1".into());
        assert_eq!(join(&mut two, &going(None), &[to(&any, 1)], &mut vec![]), ["key0"]);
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
