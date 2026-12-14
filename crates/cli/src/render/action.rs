//! Explicit action handles. An observer opens the stream, then reads the
//! board, and never submits work. A deadline drops just the observer.
use super::*;
use api::calcifer::project::render_action_key;
use std::time::Duration;

fn action_key(id: &str) -> Result<String, Error> {
    render_action_key(id).ok_or_else(|| {
        usage("render_action_invalid", "Use 1–96 characters starting with a letter or digit. Dots, underscores and dashes are also allowed.")
    })
}

pub(super) async fn submit(
    ctx: &Context,
    project: &Project,
    args: &Args,
    mut runs: Runs,
) -> Result<ExitCode, Error> {
    let id = args
        .action_id
        .clone()
        .unwrap_or_else(|| crate::util::mint_key("action"));
    let handle = action_key(&id)?;
    if matches!(runs.on.as_slice(), [On::New(_)]) {
        let quote: Option<RunQuote> = project
            .calcifer
            .post(&project.at(&["render-quotes"]), &runs, None)
            .await?;
        runs.agreed = crate::machine::agreed(ctx, quote.as_ref(), "nothing was rendered")?;
    }
    let answer: Asked = project
        .calcifer
        .post(&project.at(&["render-actions"]), &runs, Some(&handle))
        .await
        .map_err(|error| error.next(format!("cozy run wait {handle}")))?;
    let next = format!("cozy run wait {handle}");
    let jobs = &answer.board.jobs;
    if ctx.json {
        output::ndjson(&json!({"type":"receipt", "action_id":id, "handle":handle,
            "project":answer.id, "ask":answer.ask, "added":answer.added, "said":answer.said,
            "jobs":jobs.iter().map(|job| json!({"job_id":job.id, "name":job.asset, "number":job.number,
                "run":job.run, "state":job.state})).collect::<Vec<_>>(), "next":next}));
    } else {
        anstream::println!(
            "render action {handle} · {} jobs, {} new",
            jobs.len(),
            answer.added
        );
        if args.detach {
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
    follow_receipt(ctx, project, answer, &handle).await
}

async fn follow_receipt(
    ctx: &Context,
    project: &Project,
    answer: Asked,
    handle: &str,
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
    // Stored terminal outcomes survive a later board and a controller
    // restart. Materialize those first, before looking for outstanding work.
    if follow.jobs.iter().all(|job| ended(job.state)) {
        follow.begin(&answer.said);
        follow.land(project, answer.ask.as_deref()).await?;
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
    follow.begin(&answer.said);
    landed(follow, project, watch, answer.ask.as_deref()).await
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
            follow_receipt(ctx, &project, answer, handle).await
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
                output::ndjson(&json!({"type":"pending", "handle":handle, "next":next}));
            } else {
                anstream::println!("Wait budget reached. No work canceled.");
                output::next(ctx, &[&next]);
            }
            Ok(ExitCode::from(api::error::exit_code::UNFOLLOWED as u8))
        }
    }
}
