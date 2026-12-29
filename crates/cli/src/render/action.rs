//! Explicit action handles. An observer opens the stream, then reads the
//! board, and never submits work. A deadline drops just the observer.
use super::*;
use api::calcifer::project::render_action_key;
use std::time::Duration;

fn action_key(id: &str) -> Result<String, Error> {
    render_action_key(id).ok_or_else(|| {
        usage(
            "render_action_invalid",
            "Use 1–96 characters starting with a letter or digit. Dots, underscores and dashes are also allowed.",
        )
    })
}

fn should_suggest_wait(error: &Error) -> bool {
    matches!(error.kind, Kind::Unavailable | Kind::Internal) || error.code == "idempotency_conflict"
}

fn with_wait_hint(error: Error, handle: &str) -> Error {
    if should_suggest_wait(&error) {
        error.next(format!("cozy run wait {handle}"))
    } else {
        error
    }
}

pub(super) async fn submit(
    ctx: &Context,
    project: &Project,
    args: &Args,
    mut runs: Runs,
) -> Result<ExitCode, Error> {
    let explicit = args.action_id.is_some();
    let id = args
        .action_id
        .clone()
        .unwrap_or_else(|| crate::util::mint_key("action"));
    let handle = action_key(&id)?;

    // Check for an existing receipt before quoting or prompting for paid rentals,
    // so replaying an existing --action-id never re-quotes, re-prompts, or conflicts
    // when live rental prices shift.
    let existing = if explicit {
        match project
            .calcifer
            .get::<Asked>(&project.at(&["render-actions", &id]))
            .await
        {
            Ok(_) => true,
            Err(err) if err.kind == Kind::NotFound => false,
            Err(err) => return Err(with_wait_hint(err, &handle)),
        }
    } else {
        false
    };

    if !existing && matches!(runs.on.as_slice(), [On::New(_)]) {
        let quote: Option<RunQuote> = project
            .calcifer
            .post(&project.at(&["render-quotes"]), &runs, None)
            .await?;
        runs.agreed = crate::machine::agreed(
            ctx,
            quote.as_ref(),
            "nothing was rendered",
            args.acknowledge_volume_key_loss,
        )?;
    }
    let answer: Asked = project
        .calcifer
        .post(&project.at(&["render-actions"]), &runs, Some(&handle))
        .await
        .map_err(|error| with_wait_hint(error, &handle))?;
    let next = format!("cozy run wait {handle}");
    let jobs = &answer.board.jobs;
    if ctx.json {
        output::ndjson(&json!({
            "type": "receipt",
            "action_id": id,
            "handle": handle,
            "project": answer.id,
            "ask": answer.ask,
            "added": answer.added,
            "said": answer.said,
            "jobs": jobs.iter().map(|job| json!({
                "job_id": job.id,
                "name": job.asset,
                "number": job.number,
                "run": job.run,
                "state": job.state
            })).collect::<Vec<_>>(),
            "next": next
        }));
    } else {
        anstream::println!(
            "render action {handle} · {} jobs, {} new",
            jobs.len(),
            answer.added
        );
        if args.detach {
            answer.said.iter().filter(|said| said.level == NoteLevel::Warning).for_each(|said| output::warn(&said.message));
            output::next(ctx, &[&next]);
        }
    }
    if args.detach {
        return Ok(ExitCode::SUCCESS);
    }
    // A replay may be arbitrarily later. Include persisted terminal rows.
    let answer = project
        .calcifer
        .get(&project.at(&["render-actions", &id]))
        .await?;
    follow_receipt(ctx, project, answer, &handle, None).await
}

async fn follow_receipt(
    ctx: &Context,
    project: &Project,
    answer: Asked,
    handle: &str,
    deadline: Option<tokio::time::Instant>,
) -> Result<ExitCode, Error> {
    let names: Vec<_> = answer
        .board
        .jobs
        .iter()
        .map(|job| job.asset.clone())
        .collect();
    let mut follow = Follow::new(ctx, &names, &Board::default());
    follow.action = Some(handle.to_owned());
    follow.mine = answer.board.jobs.iter().map(|job| job.id.clone()).collect();
    if follow.mine.is_empty() {
        if answer.added > 0 {
            return Err(Error::new(
                Kind::Unavailable,
                "render_receipt_incomplete",
                "The receipt has no job IDs. Check the project's runs.",
            )
            .next("cozy run ls"));
        }
        return Ok(follow.nothing(&answer.said));
    }
    follow.jobs = answer.board.jobs;
    let mut began = false;
    // Stored terminal outcomes survive a later board and a controller
    // restart. Materialize those first, before looking for outstanding work.
    if follow.jobs.iter().all(|job| ended(job.state)) {
        follow.begin(&answer.said);
        began = true;
        follow.land(project, answer.ask.as_slice()).await?;
        if follow.done() {
            return follow.end();
        }
    }
    let watch = project.watch().await?;
    let head: State = project
        .calcifer
        .get(&format!("{}?assets=false", project.at(&[])))
        .await?;
    follow.board(head.board.unwrap_or_default());
    if !began {
        follow.begin(&answer.said);
    }
    landed(follow, project, watch, answer.ask.as_slice(), deadline).await
}

pub(crate) fn timeout(value: &str) -> Result<Duration, String> {
    let duration = crate::util::parse_since(value)?;
    let duration = Duration::try_from(duration).map_err(|_| "invalid wait duration".to_owned())?;
    std::time::Instant::now()
        .checked_add(duration)
        .ok_or_else(|| "wait duration too large".to_owned())?;
    Ok(duration)
}

pub(crate) async fn wait(
    ctx: &Context,
    handle: &str,
    limit: Option<Duration>,
) -> Result<ExitCode, Error> {
    let deadline = limit.map(|d| tokio::time::Instant::now() + d);
    let wait = async {
        if let Some(id) = handle.strip_prefix("render:") {
            action_key(id)?;
            let project_id = crate::project::identity(ctx).await?.id;
            let calcifer = ctx.calcifer().await?;
            let answer: Asked = calcifer
                .get(&path(&[
                    "v1",
                    "projects",
                    &project_id,
                    "render-actions",
                    id,
                ]))
                .await?;
            let project = Project {
                id: project_id,
                dir: answer.path.clone(),
                calcifer,
            };
            follow_receipt(ctx, &project, answer, handle, deadline).await
        } else {
            crate::run::wait_for_run(ctx, handle).await
        }
    };
    let Some(limit) = limit else {
        return wait.await;
    };
    match tokio::time::timeout(limit, wait).await {
        Ok(result) => result,
        Err(_) => {
            let next = format!("cozy run wait {handle}");
            if ctx.json {
                output::ndjson(&json!({"type": "pending", "handle": handle, "next": next}));
            } else {
                anstream::println!("Wait budget reached. No work canceled.");
                output::next(ctx, &[&next]);
            }
            Ok(ExitCode::from(api::error::exit_code::UNFOLLOWED as u8))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn context() -> Context {
        let user_home = PathBuf::from(".");
        let loaded = api::config::Loaded {
            config: Default::default(),
            home: platform::paths::Home::under(&user_home),
            user_home,
            warnings: vec![],
        };
        Context::new(true, false, false, loaded, output::Term::detect())
    }

    #[test]
    fn wait_hint_attaches_only_for_ambiguous_or_conflict_errors() {
        let handle = "render:cut1";
        let expected = "cozy run wait render:cut1";

        let unavail = with_wait_hint(Error::new(Kind::Unavailable, "offline", "lost"), handle);
        assert!(unavail.next.iter().any(|n| n == expected));

        let conflict = with_wait_hint(Error::new(Kind::Conflict, "idempotency_conflict", "conflict"), handle);
        assert!(conflict.next.iter().any(|n| n == expected));

        let busy = with_wait_hint(Error::new(Kind::Conflict, "render_action_busy", "busy"), handle);
        assert!(!busy.next.iter().any(|n| n == expected));

        let not_found = with_wait_hint(Error::new(Kind::NotFound, "asset_unknown", "missing"), handle);
        assert!(!not_found.next.iter().any(|n| n == expected));

        let validation = with_wait_hint(Error::new(Kind::Validation, "render_action_targets", "bad"), handle);
        assert!(!validation.next.iter().any(|n| n == expected));
    }

    #[tokio::test]
    async fn paid_rental_replay_skips_quote_and_succeeds_even_if_quote_price_changed() {
        use std::{
            io::{Read as _, Write as _},
            net::TcpListener,
            sync::{
                Arc,
                atomic::{AtomicUsize, Ordering},
            },
        };

        let dir = tempfile::tempdir().unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let quote_calls = Arc::new(AtomicUsize::new(0));
        let quote_calls_server = Arc::clone(&quote_calls);
        let project_dir = dir.path().to_path_buf();

        let server = std::thread::spawn(move || {
            let receipt = serde_json::to_vec(&json!({
                "id": "proj-1",
                "ask": "ask-1",
                "path": project_dir,
                "joined": false,
                "added": 1,
                "board": {
                    "seq": 1,
                    "began_at_ms": 0,
                    "jobs": [{
                        "id": "job-paid",
                        "asset": "shot_1",
                        "state": "running",
                        "noun": "take"
                    }]
                }
            }))
            .unwrap();

            for _ in 0..2 {
                let (mut sock, _) = listener.accept().unwrap();
                sock.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
                let mut raw = Vec::new();
                let mut buf = [0u8; 4096];
                let head_end = loop {
                    let n = sock.read(&mut buf).unwrap();
                    assert_ne!(n, 0);
                    raw.extend_from_slice(&buf[..n]);
                    if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                        break pos + 4;
                    }
                };
                let head = String::from_utf8_lossy(&raw[..head_end]).into_owned();
                let content_len: usize = head
                    .lines()
                    .find_map(|line| {
                        let (k, v) = line.split_once(':')?;
                        k.eq_ignore_ascii_case("content-length").then(|| v.trim().parse().ok()).flatten()
                    })
                    .unwrap_or(0);
                while raw.len() - head_end < content_len {
                    let n = sock.read(&mut buf).unwrap();
                    assert_ne!(n, 0);
                    raw.extend_from_slice(&buf[..n]);
                }
                let req = head.lines().next().unwrap_or_default();
                if req.starts_with("POST /v1/projects/proj-1/render-quotes") {
                    quote_calls_server.fetch_add(1, Ordering::SeqCst);
                    // Simulate a shifted live quote price; replay must never hit this route.
                    let body = serde_json::to_vec(&json!({
                        "sku": "rtx5090",
                        "usd_micros_per_hour": 999_000
                    }))
                    .unwrap();
                    write!(
                        sock,
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    )
                    .unwrap();
                    sock.write_all(&body).unwrap();
                } else if req.starts_with("GET /v1/projects/proj-1/render-actions/cut1") {
                    write!(
                        sock,
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        receipt.len()
                    )
                    .unwrap();
                    sock.write_all(&receipt).unwrap();
                } else if req.starts_with("POST /v1/projects/proj-1/render-actions") {
                    write!(
                        sock,
                        "HTTP/1.1 202 Accepted\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        receipt.len()
                    )
                    .unwrap();
                    sock.write_all(&receipt).unwrap();
                } else {
                    panic!("unexpected request: {req}");
                }
            }
        });

        let ctx = context();
        let project = Project {
            id: "proj-1".into(),
            dir: dir.path().to_path_buf(),
            calcifer: Client::for_test(dir.path(), addr),
        };
        let args = Args {
            detach: true,
            action_id: Some("cut1".into()),
            names: vec!["shot_1".into()],
            on: Some("new:rtx5090".into()),
            gpus: None,
            n: 1,
            seeds: vec![],
            pickup: None,
            video_shot: None,
            rewriter: None,
            no_enhance: false,
            acknowledge_volume_key_loss: false,
        };
        let runs = Runs {
            names: vec!["shot_1".into()],
            n: 1,
            on: vec![On::New("rtx5090".into())],
            hub: String::new(),
            approve: false,
            join: false,
            pickup: None,
            question: None,
            pasted: vec![],
            character_look: None, video_shot: None, video_span: None, video_makes: None,
            returned: vec![],
            seeds: vec![],
            takes: vec![],
            gpus: None,
            agreed: None,
            rewriter: None,
            no_enhance: false,
            downloads: true,
            unattended: false,
        };

        let code = submit(&ctx, &project, &args, runs).await.unwrap();
        assert_eq!(code, ExitCode::SUCCESS);
        assert_eq!(quote_calls.load(Ordering::SeqCst), 0, "replay must never call /render-quotes");
        server.join().unwrap();
    }
}
