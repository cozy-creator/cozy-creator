//! Following a run: live progress on stderr, each output named by its digest as it lands, an LLM's words on stdout as they come
//! (xs-209), and the run's record on stdout at the end; NDJSON of Calcifer's events with `--json`, its terminal event last. A
//! followed run is over once it ended and each output's last revision landed in Calcifer (checked
//! against its digest) or failed, but for what stays on its machine; an output not saved fails the follow.
//! `--output` downloads them here (`fetch`). Ctrl-C (Esc or q in
//! `cozy run ls`) stops following and never cancels: the run is Calcifer's, and `cozy run
//! watch` reattaches.
use std::{
    collections::{HashMap, HashSet},
    fmt::Write as _,
    io::{self, Write as _},
    process::ExitCode,
    time::{Duration, Instant},
};

use api::names::shown;
use api::{
    calcifer::{
        Adjustment, EtaBasis, Event, Machine, MachineState, NoteLevel, On, OutputItem, Progress, Run, RunQuote,
        RunRequest, Stalled, Status, Submitted,
    },
    error::{Error, Kind},
};

use crate::{
    Context,
    calcifer_client::{Client, RunAddress},
    machine::{Following, Notices, route},
    output,
};

/// Submits `ask` under `key`: one key names one run forever. A run that rents carries the quote
/// its renter agreed to (`machine::agree`). What binding it said is shown, in order. One whose
/// weights no machine here has room for is said once and, at a terminal, offered a new rental in
/// its place (cl-1175): nothing of it downloaded, and nothing rented unless agreed.
pub(crate) async fn submit_request(ctx: &Context, ask: &mut RunRequest, key: &str) -> Result<Submitted, Error> {
    match submit_once(ctx, ask, key).await {
        Err(e) if e.code == "machine_disk_full" && !matches!(ask.on.as_slice(), [On::New(_)]) && asks_person(ctx) => {
            output::warn(&e.message);
            let mut rent = RunRequest { on: vec![On::New(None)], agreed: None, ..ask.clone() };
            let submitted = submit_once(ctx, &mut rent, &mint_key()).await?;
            *ask = rent;
            Ok(submitted)
        }
        submitted => submitted,
    }
}

/// A person at a terminal answers a question: not `--json`, nor `--yes`, which agrees to nothing it didn't ask for.
fn asks_person(ctx: &Context) -> bool {
    use std::io::IsTerminal as _;
    !ctx.json && !ctx.yes && std::io::stdin().is_terminal() && std::io::stderr().is_terminal()
}

async fn submit_once(ctx: &Context, ask: &mut RunRequest, key: &str) -> Result<Submitted, Error> {
    let calcifer = ctx.calcifer().await?;
    if matches!(ask.on.as_slice(), [On::New(_)]) && ask.agreed.is_none() {
        // Owner decision (2026-12-16, cl-1368): pass `key` to `/v1/run-quotes` and keep `ask.agreed`
        // across `preparing` retries so `model=auto` asks for confirmation once against the ceiling.
        let quoted: Option<RunQuote> = calcifer.post("/v1/run-quotes", &*ask, Some(key)).await?;
        ask.agreed = crate::machine::agreed(ctx, quoted.as_ref(), "the run was not sent")?;
    }
    let route = match &ask.project {
        Some(project) => crate::calcifer_client::path(&["v1", "projects", project, "runs", "submit"]),
        None => "/v1/runs".into(),
    };
    let submitted: Submitted = calcifer.post(&route, &*ask, Some(key)).await?;
    for note in &submitted.notes {
        match note.level {
            NoteLevel::Info => output::say(ctx, &note.message),
            NoteLevel::Warning => output::warn(&note.message),
        }
    }
    Ok(submitted)
}

/// Asks Calcifer's job `target` (`api::calcifer::hub::job`) with `input` as its fields, under a fresh key, quoted and agreed first
/// when it rents: the run it became. Local code not yet ready on its machine is installed first, then asked again under that key.
pub(crate) async fn job(ctx: &Context, target: &str, input: &impl serde::Serialize, on: Option<On>, code: Option<api::code::LocalCode>, project: Option<String>) -> Result<Run, Error> {
    let mut ask = RunRequest { project, ..RunRequest::job(target, input, on, ctx.hub().to_string(), code) };
    let key = mint_key();
    loop {
        let submitted = submit_request(ctx, &mut ask, &key).await?;
        if !submitted.preparing {
            return Ok(submitted.run);
        }
        let install = settle(ctx, submitted.run).await?;
        if !settled(&install) {
            // Following stopped: the install goes on, and nothing more is asked.
            return Ok(install);
        }
        // cozy updated itself for it (cl-978): the job goes on as the new cozy.
        crate::update::after_update(ctx, &install)?;
    }
}

/// One of Calcifer's own runs (`Kind::Here`), followed quietly to its end: its result, or the refusal it ended with, whole.
pub(crate) async fn done<T: serde::de::DeserializeOwned>(ctx: &Context, run: Run) -> Result<T, Error> {
    let run = settle(ctx, run).await?;
    let show = again(&run);
    let result = run.result.clone().unwrap_or_default();
    match run.status {
        Status::Completed => serde_json::from_value(result).map_err(|e| Error::new(Kind::Internal, "untyped_answer", format!("{}'s result: {e}", named(&run)))),
        Status::Failed | Status::Canceled => Err(serde_json::from_value(result["error"].clone()).unwrap_or_else(|_| {
            let reason = run.reason.clone().unwrap_or_default();
            Error::new(Kind::Unavailable, "run_failed", format!("{}: {}", run.target, reason.message)).next(&show)
        })),
        _ => Err(Error::new(Kind::Unavailable, "run_unfollowed", format!("Stopped watching {}; it is still running", named(&run))).next(&show)),
    }
}

/// What names `run` to `cozy run watch` from any folder: `KEY-N` (cl-987), or its id for one another client sent.
pub(crate) fn handle(run: &Run) -> String {
    match run.name.is_empty() {
        true => run.id.to_string(),
        false => run.name.clone(),
    }
}

/// Whether `run` is one of Calcifer's jobs (an install, a download, an update: cl-1028): no project's run, it has no name, and its
/// machine shows it.
pub(crate) fn is_job(run: &Run) -> bool {
    run.project_id.is_none() && run.name.is_empty()
}

/// How a person reads `run`: `run SE-5`, or a job by what it does and where (`sdxl@1.0 on local`).
pub(crate) fn named(run: &Run) -> String {
    match is_job(run) {
        true => format!("{} on {}", run.target, run.machine.as_deref().unwrap_or("this computer")),
        false => format!("run {}", handle(run)),
    }
}

/// What follows `run` again: `cozy run watch SE-5`, or a job's machine.
pub(crate) fn again(run: &Run) -> String {
    match is_job(run) {
        true => format!("cozy machine show {}", run.machine.as_deref().unwrap_or("local")),
        false => format!("cozy run watch {}", handle(run)),
    }
}

/// A fresh idempotency key.
pub(crate) fn mint_key() -> String {
    crate::util::mint_key("idem")
}

/// Exit code when following detaches on SIGINT/SIGTERM while the run or its outputs continue.
pub(crate) const UNFOLLOWED: u8 = api::error::exit_code::UNFOLLOWED as u8;

/// 0 for a run that completed and saved its outputs, 1 for one that failed or was canceled,
/// 3 (`UNFOLLOWED`) when detached while still running or saving outputs (matching `machine rent`).
/// A run that makes no progress is followed on, its warning shown (cl-977): only its end, or
/// Ctrl-C/SIGTERM, ends the following.
pub(crate) fn exit_code(run: &Run) -> ExitCode {
    match run.status {
        Status::Completed if !owed(run) => ExitCode::SUCCESS,
        Status::Completed => ExitCode::from(UNFOLLOWED),
        Status::Failed | Status::Canceled => ExitCode::FAILURE,
        Status::Queued | Status::InProgress | Status::Unknown => ExitCode::from(UNFOLLOWED),
    }
}

/// Follows `run` to its end and its outputs to this computer, until Ctrl-C, which stops following
/// and never the run; answers the run as it ended, or as it was when following stopped. An output
/// that was not saved is a refusal naming it, after the record.
pub(crate) async fn follow(ctx: &Context, run: Run) -> Result<Run, Error> {
    follow_until(ctx, run, crate::util::interrupt()).await
}

/// `cozy run watch` until `stop`, which never cancels the run: the live view, then the record.
pub(crate) async fn follow_until(
    ctx: &Context,
    run: Run,
    stop: impl Future<Output = ()>,
) -> Result<Run, Error> {
    let (run, interrupted, wrote, stdout) = watch(ctx, run, ctx.json, stop).await?;
    if !ctx.json && (stdout == output::StdoutState::Open || matches!(run.status, Status::Failed | Status::Canceled)) {
        record_after(ctx, &run, wrote.as_deref())?;
    }
    match interrupted {
        true => Ok(run),
        false => saved(run),
    }
}

/// [`follow`] for a command a run carries out (`machine update`, `package install`, `model install`, `model upload`, `model
/// quantize`): a run that failed or was canceled is the command's refusal, said once as a typed error with its reason's code and
/// remedy (`--json`: the envelope after the run's events, cl-998).
pub(crate) async fn carry_out(ctx: &Context, run: Run) -> Result<Run, Error> {
    let (run, interrupted, wrote, stdout) = watch(ctx, run, ctx.json, crate::util::interrupt()).await?;
    if matches!(run.status, Status::Failed | Status::Canceled) {
        let reason = run.reason.clone().unwrap_or_default();
        let code = if reason.code.is_empty() { "run_failed" } else { reason.code.as_str() };
        let mut line = format!("{} {}", named(&run), status_word(run.status));
        if !reason.message.is_empty() {
            let _ = write!(line, ": {}", reason.message);
        }
        return Err(failure_next(&run).into_iter().fold(Error::new(Kind::Unavailable, code, line), Error::next));
    }
    if !ctx.json && stdout == output::StdoutState::Open {
        record_after(ctx, &run, wrote.as_deref())?;
    }
    match interrupted {
        true => Ok(run),
        false => saved(run),
    }
}

/// `run` as `event` moves it: its record anew, or one of its outputs. An event's record names no project, so the run keeps the
/// one it was followed in, which every read after it names (cl-885: the last read after a restart asked the global route).
fn absorb(run: &mut Run, event: &Event) {
    match event {
        Event::Created { run: now, .. } | Event::Queued { run: now, .. } | Event::InProgress { run: now, .. }
        | Event::Completed { run: now, .. } | Event::Failed { run: now, .. } | Event::Canceled { run: now, .. } => {
            *run = Run { project: now.project.clone().or(run.project.take()), project_id: now.project_id.clone().or(run.project_id.take()), ..now.clone() };
        }
        Event::OutputAdded { output_index, item, .. } | Event::OutputDone { output_index, item, .. } | Event::OutputLanded { output_index, item, .. } => {
            let at = *output_index as usize;
            if at < run.output.len() {
                run.output[at] = item.clone();
            } else if at == run.output.len() {
                run.output.push(item.clone());
            }
        }
        _ => {}
    }
}

/// An output still owed to Calcifer.
fn owed(run: &Run) -> bool {
    run.output.iter().any(OutputItem::owed)
}

/// `run`, once each of its outputs' last revision landed; else a refusal naming those that did not.
fn saved(run: Run) -> Result<Run, Error> {
    let lost: Vec<String> = run
        .output
        .iter()
        .filter(|item| !item.is_checkpoint() && !item.stays && item.url.is_none())
        .map(|item| match &item.export_error {
            Some(error) => format!("{} ({error})", item_name(item)),
            None => format!("{} (still saving when following ended)", item_name(item)),
        })
        .collect();
    if lost.is_empty() || !settled(&run) {
        return Ok(run);
    }
    let show = again(&run);
    Err(Error::new(
        Kind::Unavailable,
        "output_not_saved",
        format!(
            "{} {}. Outputs not saved: {}",
            named(&run),
            status_word(run.status),
            lost.join(", ")
        ),
    )
    .remedy("Watch again to download outputs still held by the machine")
    .next(&show))
}

/// Follows a run another one waits on (local code's install): its progress on stderr, `--json`
/// too, so an install is never silent; no record and no events of its own.
pub(crate) async fn settle(ctx: &Context, run: Run) -> Result<Run, Error> {
    Ok(watch(ctx, run, false, crate::util::interrupt()).await?.0)
}

/// Renders `run`'s events until it ended and its outputs landed or failed (NDJSON with `events`,
/// its terminal event held back to come last, as the run then stands); `stop` ends it early and
/// says so. Also the output whose words it wrote on stdout as they came (xs-209).
async fn watch(
    ctx: &Context,
    run: Run,
    events_out: bool,
    stop: impl Future<Output = ()>,
) -> Result<(Run, bool, Option<String>, output::StdoutState), Error> {
    let calcifer = ctx.calcifer().await?;
    let address = RunAddress::of(&run);
    let mut events = calcifer.events_until_landed(&address, 0);
    let mut view = View::new(ctx, &run);
    let mut text_deltas = TextDeltaCursor::default();
    let mut stdout = output::StdoutState::Open;
    let mut interrupt = std::pin::pin!(stop);
    let mut terminal = None;
    // The run as its stream says it, so an end needs no read: a vault locks as its work ends.
    let mut latest = run.clone();
    // The rental the run was placed on, followed until it is known whether its Hub placed it far
    // away: the Hub decides after it accepts the order.
    let mut placing: Option<Following> = None;
    let mut notices = Notices::default();
    let mut tick = tokio::time::interval(Duration::from_secs(1));
    loop {
        // One read of the stream, kept going across the view's ticks: a reconnect's pause and retries carry on.
        let event = {
            let mut reading = std::pin::pin!(events.next());
            loop {
                tokio::select! {
                    _ = tick.tick() => view.tick(),
                    next = next_of(&mut placing, &calcifer), if placing.is_some() => match next {
                        Ok(Some(machine)) if !placed(&view, &machine, &mut notices) => {}
                        _ => placing = None,
                    },
                    _ = &mut interrupt => {
                        view.done()?;
                        let run = calcifer.run(&address).await?;
                        let (n, again, id) = (named(&run), again(&run), handle(&run));
                        output::say(ctx, &match settled(&run) {
                            true => format!("stopped following: {n} ended and its outputs are still being saved; `{again}` follows them"),
                            false => format!("stopped following: {n} keeps running; `{again}` follows it again, `cozy run cancel {id}` cancels it"),
                        });
                        let state = if events_out { stdout } else { view.stdout };
                        return Ok((run, true, view.writing.clone(), state));
                    }
                    event = &mut reading => break event,
                }
            }
        };
        let event = match event {
            Some(Ok(event)) => match text_deltas.filter(event) {
                Some(event) => Some(Ok(event)),
                None => continue,
            },
            other => other,
        };
        if let Some(Ok(event)) = &event {
            absorb(&mut latest, event);
        }
        match event {
            None => {
                let run = match settled(&latest) && !owed(&latest) {
                    true => latest.clone(),
                    false => calcifer.run(&address).await?,
                };
                // Its Calcifer stopped with an output still owed: wait on the next one.
                if settled(&run) && owed(&run) {
                    events.again();
                    continue;
                }
                view.done()?;
                if let Some(sequence_number) = terminal
                    && stdout == output::StdoutState::Open
                {
                    stdout = output::try_ndjson(&Event::lifecycle(sequence_number, run.clone(), false))?;
                }
                let state = if events_out { stdout } else { view.stdout };
                return Ok((run, false, view.writing.clone(), state));
            }
            Some(Err(error)) => {
                let _ = view.done();
                return Err(error);
            }
            Some(Ok(event)) if events.restarted() && !events_out => {
                let before = view.machine.clone();
                view.on(&event)?;
                if let Some(name) = view.machine.as_deref().filter(|_| view.machine != before) {
                    placing = follow_placement(&calcifer, &view, name, &mut notices).await;
                }
            }
            Some(Ok(event)) if events_out && event.is_terminal() => {
                terminal = event.sequence_number();
            }
            Some(Ok(event)) if events_out => {
                if stdout == output::StdoutState::Open {
                    stdout = output::try_ndjson(&event)?;
                }
            }
            Some(Ok(event)) => {
                let before = view.machine.clone();
                view.on(&event)?;
                if let Some(name) = view.machine.as_deref().filter(|_| view.machine != before) {
                    placing = follow_placement(&calcifer, &view, name, &mut notices).await;
                }
            }
        }
    }
}

/// Follows the machine a run was placed on while it boots, saying the Hub's notices of it as they
/// appear; a machine already up needs no following.
async fn follow_placement(
    calcifer: &Client,
    view: &View,
    name: &str,
    notices: &mut Notices,
) -> Option<Following> {
    let machine: Machine = calcifer.get(&route(name).ok()?).await.ok()?;
    if placed(view, &machine, notices) {
        return None;
    }
    let (following, machine) = Following::open(calcifer, name).await.ok()?;
    (!placed(view, &machine, notices)).then_some(following)
}

async fn next_of(
    placing: &mut Option<Following>,
    calcifer: &Client,
) -> Result<Option<Machine>, Error> {
    match placing {
        Some(following) => following.next(calcifer).await,
        None => std::future::pending().await,
    }
}

/// Says each notice the Hub gives of the run's rental as it appears: true once the machine is done
/// booting, when nothing more is followed.
fn placed(view: &View, machine: &Machine, notices: &mut Notices) -> bool {
    for note in notices.fresh(machine) {
        view.line(&format!("  {note}"));
    }
    machine.state != MachineState::Booting
}

pub(crate) fn settled(run: &Run) -> bool {
    matches!(
        run.status,
        Status::Completed | Status::Failed | Status::Canceled
    )
}

/// The run's record: number, status, machine, outputs, the result's scalars, and why it ended.
pub(crate) fn record(ctx: &Context, run: &Run) -> Result<(), Error> {
    record_after(ctx, run, None)
}

/// [`record`], less the field whose words were written as they came (`wrote`, xs-209): they are on stdout already.
fn record_after(ctx: &Context, run: &Run, wrote: Option<&str>) -> Result<(), Error> {
    let mut out = anstream::stdout().lock();
    output::stdout_result(write_record(ctx, run, wrote, &mut out).and_then(|()| out.flush()))
        .map_err(|error| Error::internal("stdout_write", format!("Could not write the run record: {error}")))
}

pub(super) fn write_record(
    ctx: &Context,
    run: &Run,
    wrote: Option<&str>,
    out: &mut impl io::Write,
) -> io::Result<()> {
    if ctx.json {
        return writeln!(out, "{}", output::format_json(run));
    }
    if matches!(run.status, Status::Failed | Status::Canceled) {
        let mut line = match is_job(run) {
            true => format!("{} {}", named(run), status_word(run.status)),
            false => format!("Run {} {}", handle(run), status_word(run.status)),
        };
        if let Some(reason) = &run.reason {
            if !reason.code.is_empty() {
                let _ = write!(line, " [{}]", reason.code);
            }
            if !reason.message.is_empty() {
                let _ = write!(line, ": {}", reason.message);
            }
        }
        output::failure(ctx, &line, &failure_next(run));
        return Ok(());
    }
    fields_after(ctx, run, wrote).write(out)?;
    write_next(ctx, run, out)
}

/// The failure's suggested actions, followed by full diagnostics when space permits.
fn failure_next(run: &Run) -> Vec<String> {
    let mut next = Vec::new();
    // Its machine shut down under it (cl-1085): asked again where it finishes soonest now.
    let retry = run.reason.as_ref().filter(|reason| reason.code == api::calcifer::MACHINE_LOST).map(|_| format!("cozy run retry {}", handle(run)));
    for command in retry.into_iter().chain(run.reason.iter().flat_map(|reason| reason.next.iter().cloned()))
        .chain([format!("cozy run watch {} --full", handle(&run))])
    {
        if !command.trim().is_empty() && !next.contains(&command) {
            next.push(command);
        }
        if next.len() == 2 {
            break;
        }
    }
    next
}

/// A weights output's commit.
fn checkpoint(reference: &api::machine::CheckpointRef) -> String {
    let mut shown = format!("commit {}@{}", reference.model_id, reference.revision);
    if !reference.lane.is_empty() {
        let _ = write!(shown, " ({})", reference.lane);
    }
    shown
}

/// What keyed a memoizable run's code (`Memo::basis`), for a person.
pub(super) fn keyed(basis: &str) -> &'static str {
    match basis {
        "closure" => ", keyed on its code closure",
        "package" => ", keyed on its whole package",
        "identity" => ", keyed on its declared operation identity",
        _ => "",
    }
}

/// Where the plan sent it and what it quoted there: `enishi, to finish in 20 s (measured, warm; 9 s preparing, 0.3 GiB to fetch)`;
/// `local, its time unknown: nothing measured times it there (none)`.
fn placed_words(placed: &api::calcifer::Placed) -> String {
    let basis = match placed.basis {
        api::machine::Basis::Scaled => "estimated".to_owned(),
        basis => serde_json::to_value(basis).ok().and_then(|basis| basis.as_str().map(str::to_owned)).unwrap_or_default(),
    };
    let warm = if placed.warm { ", warm" } else { "" };
    let fetch = match placed.fetch_bytes {
        0 => String::new(),
        bytes => format!(", {} to fetch", output::bytes(bytes)),
    };
    let preparing = match placed.prepare_ms / 1000 {
        0 => String::new(),
        s => format!("; {s} s preparing{fetch}"),
    };
    match placed.finish_at_ms {
        Some(finish) => format!("{}, to finish in {} s ({basis}{warm}{preparing})", placed.machine, (finish - placed.quoted_at_ms).max(0) / 1000),
        None => format!("{}, its time unknown: nothing measured times it there ({basis}{warm}{preparing})", placed.machine),
    }
}

/// The record's fields, for a person.
pub(super) fn fields(ctx: &Context, run: &Run) -> output::Record {
    fields_after(ctx, run, None)
}

fn fields_after(ctx: &Context, run: &Run, wrote: Option<&str>) -> output::Record {
    let mut record = output::Record::new()
        .field("run", handle(&run))
        .field("target", &run.target)
        .field("status", status(run))
        .field("machine", run.machine.as_deref().unwrap_or("—"));
    if let Some(retry) = &run.retry {
        record = record.field("attempt", retry.to_string().trim_start_matches("attempt "));
    }
    if let Some(placed) = &run.placed {
        record = record.field("placed", placed_words(placed));
    }
    if let Some(routed) = &run.routed {
        let mut summary = routed.tool.clone();
        if let Some(ckpt) = routed.checkpoint.as_deref() {
            summary.push_str(&format!(" ({ckpt})"));
        }
        if !routed.loras.is_empty() {
            let loras: Vec<String> = routed
                .loras
                .iter()
                .map(|l| format!("{}@{:.2}", l.model, l.strength.unwrap_or(1.0)))
                .collect();
            summary.push_str(&format!(" + [{}]", loras.join(", ")));
        }
        record = record.field("routed", summary);
    }
    if let Some(gpu) = &run.gpu {
        record = record.field("gpu", gpu);
    }
    if let Some(waiting) = run.waiting.as_deref().filter(|_| !settled(run)) {
        record = record.field("waiting", waiting);
    }
    if let Some(progress) = run.progress.as_ref().filter(|_| !settled(run)) {
        record = record.field("progress", said(progress));
        if let Some(left) = left(progress) {
            record = record.field("left", left);
        }
    }
    if let Some(stalled) = run.stalled.as_ref().filter(|_| !settled(run)) {
        record = record.field("stalled", format!("{}. It keeps running until you end it", stalled_words(stalled)));
    }
    // All of its time: until its machine started it, executing there, and recording it here after.
    let s = crate::util::seconds_ms;
    match (run.execution_ms, run.started_at_ms, run.settled_at_ms) {
        (Some(ms), Some(started), Some(settled)) => {
            let (ms, created) = (ms as i64, run.created_at_ms);
            let parts = format!("{} to start + {} executing + {} to record", s(started - created), s(ms), s(settled - started - ms));
            record = record.field("time", format!("{} = {parts}", s(settled - created)));
        }
        (Some(ms), ..) => record = record.field("execution", s(ms as i64)),
        _ => {}
    }
    if let Some(memo) = &run.memo {
        let done = match memo.memoized {
            true => format!("served from {}'s memo", run.machine.as_deref().unwrap_or("its machine")),
            false => "computed".to_owned(),
        };
        record = record.field("memo", format!("{done}{}", keyed(&memo.basis)));
    }
    if let Some(reason) = &run.reason {
        record = record.field("reason", format!("{} ({})", reason.message, reason.code));
        for next in &reason.next {
            record = record.field("next", next);
        }
        if !reason.detail.is_empty() {
            record = record.field("traceback", output::cut(ctx, &reason.detail, true));
        }
        if let Some(machine) = run.machine.as_deref().filter(|_| run.status == Status::Failed) {
            record = record.field("full log", format!("cozy machine logs {machine} -n 0"));
        }
    }
    for item in for_people(run) {
        let shown = match (&item.url, &item.export_error) {
            _ if let Some(reference) = &item.checkpoint => checkpoint(reference),
            (Some(_), _) => landed(item),
            (None, Some(error)) => format!("not saved: {error}"),
            (None, None) => output::bytes(item.length),
        };
        record = record.field(&item_name(item), shown);
    }
    if run.output.iter().all(|item| item.stays) {
        for item in &run.output {
            if let Some(artifact) = &item.artifact {
                let mut shown = artifact.clone();
                if let Some(lease) = &item.lease_id {
                    let _ = write!(shown, " (lease {lease})");
                }
                record = record.field(&item_name(item), shown);
            }
        }
    }
    if let Some(serde_json::Value::Object(result)) = &run.result {
        for (key, value) in result {
            let named = run.output.iter().any(|item| &item.name == key);
            if named || wrote == Some(key.as_str()) || value.is_object() || value.is_array() || value.is_null() {
                continue;
            }
            let text = value.as_str().map_or_else(|| value.to_string(), str::to_owned);
            record = record.field(key, output::cut(ctx, &text, false));
        }
    }
    for row in &run.adjustments {
        record = record.note(adjustment(row));
    }
    for warning in &run.warnings {
        // A mention its function can't use was left out: said once, nothing to act on.
        let said = if warning.code == api::calcifer::MENTION_UNUSED { "note" } else { "warning" };
        record = record.note(format!("{said}: {}", warning.message));
    }
    record
}

/// One adjustment as a line: `adjusted assets.2.asset: 21.4 -> 15 (video truncated to 15 s)
/// [policy]`; a warning reads `warn field: reason [source]`, and an input the function has no use for
/// `ignored field: what (why) [source]`.
fn adjustment(row: &Adjustment) -> String {
    let mut line = format!("{} {}:", row.kind, row.field);
    if !matches!(row.kind.as_str(), "warn" | "ignored") {
        let _ = write!(line, " {} -> {}", row.requested, row.applied);
    }
    let _ = match (row.kind.as_str(), row.reason.as_str()) {
        (_, "") => Ok(()),
        ("ignored", reason) => write!(line, " {} ({reason})", row.requested),
        ("warn", reason) => write!(line, " {reason}"),
        (_, reason) => write!(line, " ({reason})"),
    };
    if !row.source.is_empty() {
        let _ = write!(line, " [{}]", row.source);
    }
    line
}

/// What to do next with `run`: follow it while it goes on, show it when it did not succeed.
pub(super) fn write_next(ctx: &Context, run: &Run, out: &mut impl io::Write) -> io::Result<()> {
    if ctx.json {
        return Ok(());
    }
    let watch = again(run);
    match run.status {
        Status::Completed => Ok(()),
        Status::Failed | Status::Canceled => {
            for command in failure_next(run).iter().take(2) {
                writeln!(out, "{}", output::next_line(command))?;
            }
            Ok(())
        }
        _ if run.stalled.is_some() => {
            let logs = run.machine.as_ref().map(|machine| format!("cozy machine logs {machine} -n 40"));
            for command in [format!("cozy run cancel {}", handle(run)), logs.unwrap_or(watch)] {
                writeln!(out, "{}", output::next_line(&command))?;
            }
            Ok(())
        }
        _ => writeln!(out, "{}", output::next_line(&watch)),
    }
}

/// A status's word.
pub(super) fn status_word(status: Status) -> &'static str {
    match status {
        Status::Queued => "queued",
        Status::InProgress => "in_progress",
        Status::Completed => "completed",
        Status::Failed => "failed",
        Status::Canceled => "canceled",
        Status::Unknown => "unknown",
    }
}

/// The status as people read it: `canceling` once a cancel is asked, `⚠` when warned.
pub(super) fn status(run: &Run) -> String {
    let mut status = status_word(run.status).to_owned();
    if run.cancel_requested && !settled(run) {
        status = "canceling".into();
    }
    if run.warnings.iter().any(|warning| warning.code != api::calcifer::MENTION_UNUSED) {
        status.push_str(" ⚠");
    }
    status
}

/// The outputs a person is told of: not what stays on its machine. `--json` lists them all.
pub(crate) fn for_people(run: &Run) -> Vec<&OutputItem> {
    run.output.iter().filter(|item| !item.stays).collect()
}

/// A landed output as a person reads it: the start of its digest, which a box takes, and its size.
fn landed(item: &OutputItem) -> String {
    let digest = item.sha256.map(|digest| digest.to_string()).unwrap_or_default();
    let hex = digest.trim_start_matches("sha256:");
    match hex.is_empty() {
        true => output::bytes(item.length),
        false => format!("{}  {}", &hex[..hex.len().min(12)], output::bytes(item.length)),
    }
}

fn item_name(item: &OutputItem) -> String {
    match item.index {
        0 => item.name.clone(),
        index => format!("{} {index}", item.name),
    }
}

/// Deduplicates and trims overlapping streamed `output_text.delta` frames by
/// `(output_index, part_index, item_id, byte_offset)` so reconnecting mid-stream or following an
/// older Calcifer daemon never duplicates committed UTF-8 bytes.
#[derive(Default)]
struct TextDeltaCursor {
    emitted: HashMap<(u32, u32, String), usize>,
}

impl TextDeltaCursor {
    fn advance<'a>(
        &mut self,
        output_index: u32,
        part_index: Option<u32>,
        item_id: &str,
        delta: &'a str,
        byte_offset: Option<u64>,
    ) -> Option<(&'a str, Option<u64>)> {
        if delta.is_empty() {
            return None;
        }
        let key = (output_index, part_index.unwrap_or(0), item_id.to_owned());
        let said = self.emitted.get(&key).copied().unwrap_or(0);
        let Some(raw_off) = byte_offset else {
            self.emitted.insert(key, said.saturating_add(delta.len()));
            return Some((delta, None));
        };
        let Ok(off) = usize::try_from(raw_off) else {
            return Some((delta, byte_offset));
        };
        let end = off.saturating_add(delta.len());
        if end <= said {
            return None;
        }
        if off < said {
            let skip = said - off;
            if !delta.is_char_boundary(skip) {
                return None;
            }
            let slice = &delta[skip..];
            if slice.is_empty() {
                return None;
            }
            self.emitted.insert(key, said.saturating_add(slice.len()));
            return Some((slice, Some(said as u64)));
        }
        self.emitted.insert(key, end);
        Some((delta, byte_offset))
    }

    fn filter(&mut self, event: Event) -> Option<Event> {
        let Event::OutputTextDelta {
            output_index,
            item_id,
            mut delta,
            part_index,
            sequence,
            byte_offset,
        } = event
        else {
            return Some(event);
        };
        let (skip, adjusted_offset) = {
            let (slice, adjusted_offset) =
                self.advance(output_index, part_index, &item_id, &delta, byte_offset)?;
            (delta.len() - slice.len(), adjusted_offset)
        };
        if skip > 0 {
            delta.drain(..skip);
        }
        Some(Event::OutputTextDelta {
            output_index,
            item_id,
            delta,
            part_index,
            sequence,
            byte_offset: adjusted_offset,
        })
    }
}

/// The live view: one line redrawn in place on a terminal; sparse appended lines elsewhere.
struct View {
    bar: Option<crate::progress::Line>,
    term: output::Term,
    /// Off a terminal, what was last written: the status or stage, the tenth reached, and the
    /// minutes it had made no progress.
    shown: (String, i64, i64),
    /// What names the run (`handle`).
    number: String,
    machine: Option<String>,
    /// The run's own word for where it is (`queued`, the machine's state), and why it waits now
    /// (Calcifer's reason, as `cozy run ls` shows it): the status line says the reason first.
    state: String,
    waiting: Option<String>,
    status: Option<Status>,
    /// Which attempt it is past its first (cl-1173): the status line says it last; the log's warning says why.
    attempt: Option<String>,
    /// The output items already named.
    named: HashSet<String>,
    /// The log's warnings already said: each once.
    warned: HashSet<String>,
    /// The progress last shown, and when its step count last moved: a step running far past its
    /// stage's pace says so.
    last: Option<(Progress, Instant)>,
    /// The run has stopped moving, as Calcifer says.
    stalled: Option<Stalled>,
    /// The output whose words it writes on stdout as they come (xs-209): one, the first that says any. Then they are its progress,
    /// and no status line crosses them; `written` once its line was ended.
    writing: Option<String>,
    written: bool,
    text_deltas: TextDeltaCursor,
    stdout: output::StdoutState,
}

impl View {
    fn new(ctx: &Context, run: &Run) -> Self {
        output::say(ctx, &match is_job(run) {
            true => named(run),
            false => format!("run {} · {}", handle(run), run.target),
        });
        let bar = (!ctx.json && ctx.term.stderr).then(|| {
            let bar = crate::progress::Line::stderr(true, None, |s| {
                format!("{} {} {} {}", s.spinner(), s.msg(), crate::progress::WIDE_BAR, s.elapsed())
            });
            bar.steady(Duration::from_millis(120));
            bar
        });
        let mut view = Self {
            term: ctx.term,
            bar,
            shown: (String::new(), -1, 0),
            number: handle(&run),
            machine: None,
            state: String::new(),
            waiting: None,
            status: None,
            attempt: None,
            named: HashSet::new(),
            warned: HashSet::new(),
            last: None,
            stalled: None,
            writing: None,
            written: false,
            text_deltas: TextDeltaCursor::default(),
            stdout: output::StdoutState::Open,
        };
        view.lifecycle(run);
        view
    }

    fn line(&self, text: &str) {
        match &self.bar {
            Some(bar) => bar.println(shown(text)),
            None => anstream::eprintln!("{}", shown(text)),
        }
    }

    fn on(&mut self, event: &Event) -> Result<(), Error> {
        match event {
            Event::Created { run, .. }
            | Event::Queued { run, .. }
            | Event::InProgress { run, .. } => self.lifecycle(run),
            Event::Completed { run, .. }
            | Event::Failed { run, .. }
            | Event::Canceled { run, .. }
                if owed(run) =>
            {
                self.status("saving its outputs")
            }
            Event::Waiting { reason, .. } => {
                self.waiting = Some(reason.clone()).filter(|r| !r.is_empty());
                self.show();
            }
            Event::Progress { progress } | Event::Arriving { progress } => self.progress(progress),
            // Each output is named once, when its file first lands; a person's terminal shows
            // where to look, the log off a terminal each revision after.
            Event::OutputLanded { item, .. } if item.stays => {}
            Event::OutputLanded { item, .. } => {
                match (item.url.as_ref(), self.named.insert(item.id.clone())) {
                    (Some(_), true) => self.line(&format!("  {}  {}", item_name(item), landed(item))),
                    (Some(_), false) if self.bar.is_none() => {
                        self.line(&format!(
                            "  {}  r{}  {}",
                            item_name(item),
                            item.rev,
                            output::bytes(item.length)
                        ));
                    }
                    _ => {}
                }
            }
            Event::OutputDone { item, .. } => {
                if let Some(error) = &item.export_error {
                    self.line(&format!("  {}  not saved: {error}", item_name(item)));
                } else if let Some(reference) = &item.checkpoint
                    && self.named.insert(item.id.clone())
                {
                    self.line(&format!("  {}  {}", item_name(item), checkpoint(reference)));
                }
            }
            // A stage the run entered shows in its progress line as it goes.
            Event::Log { level, text, .. } if !matches!(level.as_str(), "info" | "debug" | "stage") => {
                if self.warned.insert(text.clone()) {
                    self.line(&format!("  {level}: {text}"));
                }
            }
            // A call that failed is told by its run's reason, or by `cozy run watch` when its run went on.
            Event::Call { call, .. } if call.reason.is_none() => {
                let mut line = format!("  call {}", call.function);
                if !call.label.is_empty() {
                    let _ = write!(line, " ({})", call.label);
                }
                let took = call.finished_at_ms.saturating_sub(call.called_at_ms).max(0) as u64;
                let _ = write!(line, ": {} in {}", call.status, output::span(((took + 500) / 1000) as i64));
                self.line(&line);
            }
            Event::OutputTextDelta {
                output_index,
                item_id,
                delta,
                part_index,
                byte_offset,
                ..
            } => self.words_at(*output_index, *part_index, item_id, delta, *byte_offset)?,
            _ => {}
        }
        Ok(())
    }

    fn lifecycle(&mut self, run: &Run) {
        // What made it slow, said as it is known (cl-913); the log's warnings say the rest.
        for warning in run.warnings.iter().filter(|warning| matches!(warning.code.as_str(), "slow_run" | "gpu_throttled" | "runtime_without_kernels")) {
            if self.warned.insert(warning.message.clone()) {
                self.line(&format!("  warning: {}", warning.message));
            }
        }
        if run.machine.is_some() && run.machine != self.machine {
            self.machine = run.machine.clone();
            self.line(&format!(
                "  on {}",
                run.machine.as_deref().unwrap_or_default()
            ));
        }
        self.state = match (run.status, run.machine_state.as_deref(), &run.machine) {
            (Status::Queued, ..) => "queued".into(),
            (Status::InProgress, Some("queued"), Some(machine)) => format!("queued on {machine}"),
            (Status::InProgress, state, _) => state.unwrap_or("running").into(),
            _ => return,
        };
        // A replayed event of the same status knows no reason; a new status says its own.
        if run.waiting.is_some() || self.status != Some(run.status) {
            self.waiting.clone_from(&run.waiting);
        }
        self.status = Some(run.status);
        self.attempt = run.retry.as_ref().map(|retry| format!("attempt {} of {}", retry.attempt, retry.attempts));
        self.show();
        self.stalled_as(run);
    }

    /// The run stopped moving: its status line says so from then on (`tick`), and its exit says why (`exit_code`).
    fn stalled_as(&mut self, run: &Run) {
        // An event replayed as a follower attaches knows nothing of it: progress clears it.
        if let Some(stalled) = &run.stalled {
            self.stalled = Some(stalled.clone());
        }
    }

    /// The status line: why the run waits, else where it is.
    fn show(&mut self) {
        let mut text = self.waiting.clone().unwrap_or_else(|| self.state.clone());
        if let Some(attempt) = &self.attempt {
            text = format!("{text} · {attempt}");
        }
        self.status(&text);
    }

    fn status(&mut self, text: &str) {
        if self.writing.is_some() {
            return;
        }
        self.last = None; // a status says where the run is now, not its last progress
        match &self.bar {
            Some(bar) => {
                bar.set_length(0);
                bar.set_message(shown(text));
            }
            None if self.shown.0 != text => {
                self.shown = (text.to_owned(), -1, 0);
                anstream::eprintln!("  {}", shown(text));
            }
            None => {}
        }
    }

    fn progress(&mut self, progress: &Progress) {
        let stepped = match &self.last {
            Some((last, at)) if (&last.stage, last.completed) == (&progress.stage, progress.completed) => *at,
            _ => Instant::now(),
        };
        // It moved.
        if still(progress).is_none() {
            self.stalled = None;
        }
        self.last = Some((progress.clone(), stepped));
        self.show_progress();
    }

    /// The last progress again, as time passes: a step running long, or a run with no progress,
    /// says so.
    fn tick(&mut self) {
        match (&self.last, &self.stalled) {
            (Some(_), _) => self.show_progress(),
            (None, Some(stalled)) => {
                let text = format!("{} · {}", self.waiting.as_deref().unwrap_or(&self.state), stalled_words(stalled));
                self.status(&text);
            }
            (None, None) => {}
        }
    }

    fn show_progress(&mut self) {
        let Some((progress, stepped)) = self.last.clone() else { return };
        if self.writing.is_some() {
            return;
        }
        let fraction = progress.done_fraction;
        // A model thinking says only that: its thought is never shown (xs-209).
        let thinking = progress.stage.rsplit(" / ").next() == Some("thinking");
        let mut text = match thinking {
            true => format!("Thinking… {} tokens", progress.completed),
            false => said(&progress),
        };
        // At what rate bytes move: a download that crawls says so. Then how long the run has left.
        if let Some(rate) = progress.bytes_per_s {
            let _ = write!(text, " at {}/s", output::bytes(rate as u64));
        }
        if let Some(left) = left(&progress) {
            let _ = write!(text, " · {left}");
        }
        // A step running twice its stage's pace or more is named, with how long it has run.
        let pace = if progress.step_steady_ms > 0.0 { progress.step_steady_ms } else { progress.step_ms };
        let running = stepped.elapsed().as_secs_f64() * 1000.0;
        if pace > 0.0 && progress.completed < progress.total && running > 2.0 * pace {
            let _ = write!(text, " · step {} running {}", progress.completed + 1, took(running));
        }
        if let Some(waiting) = &self.waiting {
            text = format!("{waiting} · {text}");
        }
        if let Some(stalled) = &self.stalled {
            let _ = write!(text, " · {}", stalled_words(stalled));
        }
        if let Some(attempt) = &self.attempt {
            let _ = write!(text, " · {attempt}");
        }
        match &self.bar {
            Some(bar) => {
                bar.set_message(shown(&text));
                if let Some(fraction) = fraction {
                    bar.set_length(1000);
                    let pos = if !fraction.is_finite() || fraction <= 0.0 {
                        0
                    } else if fraction >= 1.0 {
                        1000
                    } else {
                        (fraction * 1000.0).floor().min(990.0) as u64
                    };
                    bar.set_position(pos);
                }
            }
            None => {
                let tenth = fraction.map_or(-1, |f| (f * 10.0) as i64);
                let minutes = still(&progress).map_or(0, |still| still / 60);
                if self.shown.0 != progress.stage || tenth > self.shown.1 || minutes > self.shown.2 {
                    self.shown = (progress.stage.clone(), tenth, minutes);
                    anstream::eprintln!("  {}", shown(&text));
                }
            }
        }
    }

    fn done(&mut self) -> Result<(), Error> {
        self.done_to(&mut anstream::stdout().lock())
    }

    fn done_to(&mut self, out: &mut impl io::Write) -> Result<(), Error> {
        if let Some(bar) = self.bar.take() {
            bar.finish_and_clear();
        }
        if self.writing.is_some() && !self.written {
            self.written = true;
            if self.stdout == output::StdoutState::Open {
                self.stdout = output::stdout_state(writeln!(out).and_then(|()| out.flush()))
                    .map_err(|error| Error::internal("stdout_write", format!("Could not write streamed output: {error}")))?;
            }
        }
        Ok(())
    }

    /// Words an output made (xs-209), on stdout as they come: the first output that says any, which ends the status line.
    fn words_at(
        &mut self,
        output_index: u32,
        part_index: Option<u32>,
        item: &str,
        delta: &str,
        byte_offset: Option<u64>,
    ) -> Result<(), Error> {
        self.words_at_to(
            output_index,
            part_index,
            item,
            delta,
            byte_offset,
            &mut anstream::stdout().lock(),
        )
    }

    fn words_at_to(
        &mut self,
        output_index: u32,
        part_index: Option<u32>,
        item: &str,
        delta: &str,
        byte_offset: Option<u64>,
        out: &mut impl io::Write,
    ) -> Result<(), Error> {
        let Some((slice, _)) = self
            .text_deltas
            .advance(output_index, part_index, item, delta, byte_offset)
        else {
            return Ok(());
        };
        self.words_to(item, slice, out)
    }

    fn words_to(&mut self, item: &str, delta: &str, out: &mut impl io::Write) -> Result<(), Error> {
        if let Some(writing) = &self.writing {
            if writing != item {
                return Ok(());
            }
        } else {
            if let Some(bar) = self.bar.take() {
                bar.finish_and_clear();
            }
            self.writing = Some(item.to_owned());
        }
        if self.stdout == output::StdoutState::Closed {
            return Ok(());
        }
        self.stdout = output::stdout_state(write!(out, "{delta}").and_then(|()| out.flush()))
            .map_err(|error| Error::internal("stdout_write", format!("Could not write streamed output: {error}")))?;
        Ok(())
    }
}

/// Where a run is: its stage, its steps of their total and their times, and its bytes of theirs;
/// a stage that counts neither, the fraction it says. A stage's first step carries its setup: its
/// time is said as the first's, never as the pace.
pub(crate) fn said(progress: &Progress) -> String {
    let mut text = progress.stage.clone();
    // A decode's tokens are a count: its total is only a cap.
    if progress.tokens() {
        let _ = write!(text, " {} tokens", progress.completed);
    } else if progress.total > 0 {
        let _ = write!(text, " {}/{}", progress.completed, progress.total);
    }
    let (done, total) = (progress.bytes_done, progress.bytes_total);
    if let Some(f) = progress.stage_fraction.filter(|_| progress.total == 0 && total == 0) {
        let _ = write!(text, " {}%", output::percent(f));
    }
    if done > 0 || total > 0 {
        if total > 0 {
            let _ = write!(text, " {}", output::byte_progress(done, total, "/"));
        } else {
            let _ = write!(text, " {}", output::bytes(done));
        }
    }
    let (last, steady) = (progress.step_ms, progress.step_steady_ms);
    let _ = match (last > 0.0, progress.completed, steady > 0.0) {
        (false, ..) => Ok(()),
        (true, 1, _) => write!(text, " · first step {}", took(last)),
        (true, _, true) => write!(text, " · {} last, {} steady", took(last), took(steady)),
        (true, ..) => write!(text, " · {} last", took(last)),
    };
    if let Some(still) = still(progress) {
        let _ = write!(text, " · no progress for {}", output::span(still));
    }
    text
}

/// How long the run has left, as Calcifer estimates it: `41s left`, `about 3m10s left` while that is
/// little trusted, `(estimated)` when it stands on another card's runs, or `estimating (first run)`
/// before its first step. Non-positive ETAs are omitted.
pub(crate) fn left(progress: &Progress) -> Option<String> {
    match (progress.eta_s, progress.eta_basis) {
        // Only the bytes it moves are known: at least that.
        (Some(left), Some(EtaBasis::Bytes)) if left > 0 => Some(format!("at least {} left", output::span(left))),
        (Some(left), Some(EtaBasis::Card)) if left > 0 => Some(format!("about {} left (estimated)", output::span(left))),
        (Some(left), _) if left > 0 => {
            let about = if progress.eta_confidence.is_some_and(|c| c < 0.5) { "about " } else { "" };
            Some(format!("{about}{} left", output::span(left)))
        }
        (None, Some(EtaBasis::FirstRun)) => Some("estimating (first run)".into()),
        _ => None,
    }
}

/// How long, in seconds, the run has made no progress, once a minute or more (the machine's time
/// of its last move): shown for its user to decide, never acted on (design stalls.md).
pub(crate) fn still(progress: &Progress) -> Option<i64> {
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis() as i64);
    let still = (now - progress.at_ms) / 1000;
    (progress.at_ms > 0 && still >= 60).then_some(still)
}

/// A stopped run for people: how long, where, and what it has cost since. By the minute: a line
/// off a terminal changes no faster.
pub(crate) fn stalled_words(stalled: &Stalled) -> String {
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis() as i64);
    let minutes = (now - stalled.since_ms).max(0) / 60_000;
    let mut text = format!("NO PROGRESS for {} on {}", output::span(minutes * 60), stalled.machine);
    if let Some(hourly) = stalled.usd_micros_per_hour {
        let so_far = hourly * minutes / 60;
        let _ = write!(text, ", {} so far at {}/h", crate::machine::usd(so_far), crate::machine::usd(hourly));
    }
    text
}

/// A step's time: tenths of a second under a minute, else minutes and seconds.
fn took(ms: f64) -> String {
    match ms < 60_000.0 {
        true => format!("{:.1}s", ms / 1000.0),
        false => output::span((ms / 1000.0) as i64),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_with_status(status: &str) -> Run {
        serde_json::from_value(serde_json::json!({
            "id": "run-1",
            "number": 1,
            "name": "CO-1",
            "kind": "call",
            "target": "sdxl/generate",
            "hub": "https://tensorhub.com",
            "machine": null,
            "status": status,
            "created_at_ms": 0
        }))
        .unwrap()
    }

    #[test]
    fn exit_code_distinguishes_completed_failed_and_detached() {
        assert_eq!(exit_code(&run_with_status("completed")), ExitCode::SUCCESS);
        assert_eq!(exit_code(&run_with_status("failed")), ExitCode::FAILURE);
        assert_eq!(exit_code(&run_with_status("canceled")), ExitCode::FAILURE);
        assert_eq!(exit_code(&run_with_status("queued")), ExitCode::from(UNFOLLOWED));
        assert_eq!(exit_code(&run_with_status("in_progress")), ExitCode::from(UNFOLLOWED));

        // Completed run whose outputs are still landing when detached also exits 3.
        let mut owed_run = run_with_status("completed");
        owed_run.output.push(
            serde_json::from_value(serde_json::json!({
                "id": "1/image",
                "name": "image",
                "index": 0,
                "rev": 1,
                "media_type": "image/png",
                "length": 1024,
                "status": "completed"
            }))
            .unwrap(),
        );
        assert_eq!(exit_code(&owed_run), ExitCode::from(UNFOLLOWED));
    }

    #[test]
    fn left_omits_non_positive_eta_and_avoids_time_left_unknown_copy() {
        let first_run = Progress {
            stage: "expanding prompt".into(),
            eta_s: None,
            eta_basis: Some(EtaBasis::FirstRun),
            ..Progress::default()
        };
        let first_run_msg = left(&first_run).expect("first_run should return concise hint");
        assert_eq!(first_run_msg, "estimating (first run)");
        assert!(!first_run_msg.to_lowercase().contains("time left"));

        let zero_eta = Progress {
            stage: "denoising".into(),
            eta_s: Some(0),
            eta_basis: Some(EtaBasis::Steps),
            ..Progress::default()
        };
        assert_eq!(left(&zero_eta), None);

        let neg_eta = Progress {
            stage: "denoising".into(),
            eta_s: Some(-5),
            eta_basis: Some(EtaBasis::Steps),
            ..Progress::default()
        };
        assert_eq!(left(&neg_eta), None);

        let pos_eta = Progress {
            stage: "denoising".into(),
            eta_s: Some(14),
            eta_confidence: Some(0.9),
            eta_basis: Some(EtaBasis::Steps),
            ..Progress::default()
        };
        assert_eq!(left(&pos_eta).as_deref(), Some("14s left"));
    }

    fn test_ctx(json: bool) -> Context {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.keep();
        Context::new(
            json,
            false,
            false,
            api::config::Loaded {
                config: Default::default(),
                home: platform::paths::Home::under(&path),
                user_home: path,
                warnings: vec![],
            },
            output::Term::detect(),
        )
    }

    #[test]
    fn streamed_words_and_record_stop_on_closed_pipe_and_report_other_write_errors() {
        let ctx = test_ctx(false);
        let run = run_with_status("in_progress");

        // Normal streaming writes deltas and ends with a newline.
        let mut view = View::new(&ctx, &run);
        let mut bytes = Vec::new();
        view.words_to("text", "hello ", &mut bytes).unwrap();
        view.words_to("text", "world", &mut bytes).unwrap();
        view.done_to(&mut bytes).unwrap();
        assert_eq!(String::from_utf8(bytes).unwrap(), "hello world\n");
        assert_eq!(view.stdout, output::StdoutState::Open);

        // Closed pipe transitions to Closed cleanly and suppresses further writes.
        let mut closed_view = View::new(&ctx, &run);
        let (reader, mut writer) = io::pipe().unwrap();
        drop(reader);
        closed_view.words_to("text", "first", &mut writer).unwrap();
        assert_eq!(closed_view.stdout, output::StdoutState::Closed);
        let mut should_not_be_written = &mut [][..];
        closed_view.words_to("text", "second", &mut should_not_be_written).unwrap();
        closed_view.done_to(&mut should_not_be_written).unwrap();

        // Non-BrokenPipe write failures (e.g. ENOSPC) propagate as stdout_write.
        let mut full_view = View::new(&ctx, &run);
        let mut full_device = &mut [][..];
        assert_eq!(full_view.words_to("text", "hello", &mut full_device).unwrap_err().code, "stdout_write");

        let mut done_view = View::new(&ctx, &run);
        let mut ok_buf = Vec::new();
        done_view.words_to("text", "hello", &mut ok_buf).unwrap();
        let mut full_done = &mut [][..];
        assert_eq!(done_view.done_to(&mut full_done).unwrap_err().code, "stdout_write");

        // Final run record handles closed pipes cleanly and propagates other write failures.
        let completed = run_with_status("completed");
        for json in [false, true] {
            let ctx = test_ctx(json);
            let (reader, mut writer) = io::pipe().unwrap();
            drop(reader);
            assert!(output::stdout_result(write_record(&ctx, &completed, None, &mut writer).and_then(|()| writer.flush())).is_ok());

            let mut full_record = &mut [][..];
            assert!(output::stdout_result(write_record(&ctx, &completed, None, &mut full_record).and_then(|()| full_record.flush())).is_err());
        }
    }

    #[test]
    fn text_delta_cursor_and_view_dedup_overlapping_utf8_offsets() {
        let ev = |delta: &str, part: u32, seq: u64, off: u64| Event::OutputTextDelta {
            output_index: 0,
            item_id: "text".into(),
            delta: delta.into(),
            part_index: Some(part),
            sequence: Some(seq),
            byte_offset: Some(off),
        };
        let prefix = format!("{}🌍###", "a".repeat(348));
        assert_eq!(prefix.len(), 355);
        let full_replayed = format!("{prefix}🚀🎉! ok");
        let events = [
            ev(&prefix, 0, 0, 0),
            ev("###", 0, 65, 352),
            ev("🚀", 0, 66, 355),
            ev("🚀🎉!", 0, 67, 355),
            ev("🚀🎉!", 0, 68, 357),
            ev(&full_replayed, 0, 0, 0),
            ev("part-1", 1, 0, 0),
        ];

        let mut cursor = TextDeltaCursor::default();
        let (mut emitted, mut part1) = (Vec::new(), Vec::new());
        for event in events.clone() {
            if let Some(Event::OutputTextDelta { delta, part_index, byte_offset, .. }) = cursor.filter(event) {
                if part_index == Some(1) { part1.push((byte_offset, delta)); } else { emitted.push((byte_offset, delta)); }
            }
        }
        let mut expected_off = 0u64;
        let mut reconstructed = String::new();
        for (off, chunk) in &emitted {
            assert_eq!(*off, Some(expected_off), "non-contiguous offset in {emitted:?}");
            expected_off += chunk.len() as u64;
            reconstructed.push_str(chunk);
        }
        assert_eq!(reconstructed, full_replayed);
        assert_eq!(emitted.len(), 4);
        assert_eq!(part1, vec![(Some(0), "part-1".to_owned())]);

        let ctx = test_ctx(false);
        let run = run_with_status("in_progress");
        let mut view = View::new(&ctx, &run);
        let mut out = Vec::new();
        for event in &events {
            if let Event::OutputTextDelta { output_index, item_id, delta, part_index: Some(0), byte_offset, .. } = event {
                view.words_at_to(*output_index, Some(0), item_id, delta, *byte_offset, &mut out).unwrap();
            }
        }
        assert_eq!(String::from_utf8(out).unwrap(), full_replayed);
    }
}
