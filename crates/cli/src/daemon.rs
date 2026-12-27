//! Project status, the logs `cozy machine logs` reads, and Calcifer's restart (`cozy update`, `cozy doctor`). Any service command starts
//! Calcifer; restarting it never stops work: machines run what they accepted, and the next Calcifer
//! resumes what it owed.
use std::process::ExitCode;

use clap::ValueEnum;
use api::error::{Error, Kind};
use jiff::{SignedDuration, Timestamp};
use serde_json::json;

use platform::tail::{Log, Start};

use crate::{Context, calcifer_client::Client, output};

/// Stops a running Calcifer and starts the installed `cozy`'s in its place, after something
/// replaced that binary. `false`: none was running, and none is started.
pub(crate) async fn restart(ctx: &Context) -> Result<bool, Error> {
    let Some(client) = Client::running(ctx).await? else {
        return Ok(false);
    };
    client.stop().await?;
    client.ready().await?;
    Ok(true)
}

#[derive(clap::Args, Debug)]
pub(crate) struct Restart {}

/// `cozy restart`: Calcifer stopped and started on the installed cozy, whoever uses it (cl-962). Runs on machines go on,
/// pages reconnect, and the new Calcifer resumes what the old one owed.
pub(crate) async fn restart_calcifer(ctx: &Context, _args: Restart) -> Result<ExitCode, Error> {
    let restarted = restart(ctx).await?;
    let holder = Client::connect(ctx).await?.ready().await?;
    if ctx.json {
        output::json(&json!({"restarted": restarted, "version": holder.version, "pid": holder.pid}));
    } else {
        let did = if restarted { "restarted" } else { "started" };
        output::say(ctx, &format!("Calcifer {did} on cozy {} (pid {})", holder.version, holder.pid));
    }
    Ok(ExitCode::SUCCESS)
}

#[derive(clap::Args, Debug)]
pub(crate) struct Status {
    #[command(subcommand)]
    command: Option<StatusCommand>,
    /// Read every file of the project and list those that are damaged. It changes nothing, and lets other work go first.
    #[arg(long)]
    check_files: bool,
}

#[derive(clap::Subcommand, Debug)]
enum StatusCommand {
    /// Dismiss the warnings that stay until you've seen them. No file is deleted.
    Dismiss,
}

/// The current project's health, active downloads, and actionable warnings.
pub(crate) async fn status(ctx: &Context, args: Status) -> Result<ExitCode, Error> {
    let mut project = crate::project::current(ctx).await?;
    if args.check_files {
        return check_files(ctx, &project.id).await;
    }
    if let Some(StatusCommand::Dismiss) = args.command {
        let client = ctx.calcifer().await?;
        for warning in project.warnings.iter().filter_map(|warning| warning.id.as_deref()) {
            let _: serde_json::Value = client.delete(&crate::calcifer_client::path(&["v1", "projects", &project.id, "warnings", warning])).await?;
        }
        project = crate::project::current(ctx).await?;
    }
    project.warnings.iter_mut().filter(|warning| warning.id.is_some()).for_each(|warning| warning.message += " `cozy status dismiss` ends this warning.");
    let downloads = active_downloads(ctx, &project.id).await;
    let attention = project.absent > 0 || !project.missing.is_empty() || !project.warnings.is_empty() || !project.unsent.is_empty();
    let mut next: Vec<String> = Vec::new();
    next.push("cozy open".to_owned());
    if !attention {
        next.push("cozy run --help".to_owned());
    }
    if !ctx.full && (project.warnings.len() > 10 || project.unsent.len() > 5) {
        next.push("cozy status --full".to_owned());
    }
    let mut cancel_machines: Vec<&str> = Vec::new();
    for dl in &downloads {
        if let Some(machine) = dl.get("machine").and_then(serde_json::Value::as_str)
            && !cancel_machines.contains(&machine)
        {
            cancel_machines.push(machine);
            next.push(format!("cozy prefetch --cancel --on {machine}"));
        }
    }
    let mut document = json!({
        "project": if ctx.full {
            json!({
                "id": project.id, "code": project.code, "key": project.key, "path": project.path, "assets": project.assets,
                "missing": project.missing, "orphans": project.orphans,
                "absent": project.absent, "run_files": project.run_files, "machines": project.machines,
            })
        } else { json!({"code": project.code, "key": project.key, "path": project.path, "machines": project.machines}) },
        "health": if attention { "needs_attention" } else { "ready" },
        "counts": {
            "unrendered_assets": project.missing.len(),
            "missing_files": project.absent,
            "warnings": project.warnings.len(),
            "downloads": downloads.len(),
        },
        "warnings": project.warnings.iter().take(if ctx.full { usize::MAX } else { 10 }).collect::<Vec<_>>(),
        "next": next,
    });
    if !downloads.is_empty() {
        document["downloads"] = json!(downloads);
    }
    if !project.unsent.is_empty() {
        document["counts"]["errors"] = json!(project.unsent.len());
        document["errors"] = json!(project.unsent.iter().take(if ctx.full { usize::MAX } else { 5 }).collect::<Vec<_>>());
    }
    // What a box's text mentions that its tool can't use: left out of its render, said once each, nothing to act on (cl-944).
    if !project.notes.is_empty() {
        document["notes"] = json!(project.notes.iter().map(|note| &note.message).collect::<Vec<_>>());
    }
    output::view(ctx, &document, &["project", "health", "counts", "downloads", "warnings", "errors", "notes", "next"])?;
    Ok(ExitCode::SUCCESS)
}

/// Every file of the project compared with its hash, some with each request, so that the line says how far it is.
async fn check_files(ctx: &Context, project: &str) -> Result<ExitCode, Error> {
    use api::calcifer::project::{CheckFiles, DamagedFile, FilesChecked};
    let client = ctx.calcifer().await?;
    let path = crate::calcifer_client::path(&["v1", "projects", project, "check-files"]);
    let line = crate::progress::Line::stderr(ctx.term.stderr, None, |line| format!("{} checking {}{} of {}  {}", line.spinner(), line.msg(), line.bytes(), line.total_bytes(), line.bytes_per_sec()));
    line.steady(std::time::Duration::from_millis(100));
    let (mut asked, mut files, mut bytes, mut damaged) = (CheckFiles::default(), 0, 0, Vec::<DamagedFile>::new());
    let ended = loop {
        let some: FilesChecked = match client.get_query(&path, &asked).await {
            Ok(some) => some,
            Err(error) => break Some(error),
        };
        if let Some(all) = some.all { line.set_length(all.bytes); }
        (files, bytes) = (files + some.files, bytes + some.bytes);
        damaged.extend(some.damaged);
        line.set_position(bytes);
        if !damaged.is_empty() { line.set_message(format!("({} damaged) ", damaged.len())); }
        if some.done { break None; }
        asked.after = some.after;
    };
    line.finish_and_clear();
    let sound = damaged.is_empty();
    // Broken off, it still says what it found: of so many files.
    if ended.is_none() || !sound {
        output::view(ctx, &json!({ "files": files, "bytes": bytes, "damaged": damaged }), &["files", "bytes", "damaged"])?;
    }
    match ended {
        Some(error) => Err(error),
        None => Ok(if sound { ExitCode::SUCCESS } else { ExitCode::FAILURE }),
    }
}

async fn active_downloads(ctx: &Context, project_id: &str) -> Vec<serde_json::Value> {
    let Ok(calcifer) = ctx.calcifer().await else {
        return vec![];
    };
    let Ok(list) = calcifer
        .get_query::<_, api::calcifer::MachineList>("/v1/machines", &[("project", project_id)])
        .await
    else {
        return vec![];
    };
    let mut out = Vec::new();
    for machine in list.machines {
        let Some(status) = machine.status else { continue };
        for op in status.activity {
            if op.kind != api::calcifer::OperationKind::Download {
                continue;
            }
            let target = if op.release.is_empty() {
                op.subject.clone()
            } else {
                format!("{}@{}", op.subject, op.release)
            };
            out.push(json!({
                "machine": machine.name,
                "subject": target,
                "stage": op.stage,
                "bytes_done": op.bytes_done,
                "bytes_total": op.bytes_total,
                "speculative": op.speculative,
            }));
        }
    }
    out
}

/// Which of a machine's logs, and how much of it.
#[derive(clap::Args, Debug)]
pub(crate) struct LogQuery {
    /// Choose the machine, transfer, memory or local Calcifer log.
    #[arg(value_enum, ignore_case = true, default_value_t = LogName::Engine)]
    log: LogName,
    /// Keep printing as it grows.
    #[arg(short, long)]
    follow: bool,
    /// The newest N lines; 0 prints every line it keeps.
    #[arg(short = 'n', long, value_name = "N", default_value_t = 200)]
    lines: usize,
    /// Only lines from the last DURATION, such as 90s, 30m, 48h, 7d or 2w.
    #[arg(long, value_name = "DURATION", value_parser = crate::util::parse_since)]
    since: Option<SignedDuration>,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum LogName {
    Engine,
    Tensorfs,
    Memory,
    Calcifer,
}

impl LogName {
    fn as_str(self) -> &'static str {
        match self {
            LogName::Engine => "engine",
            LogName::Tensorfs => "tensorfs",
            LogName::Memory => "memory",
            LogName::Calcifer => "calcifer",
        }
    }
}

/// A machine's log through Calcifer: its newest lines from the last `--since`, then, with
/// `--follow`, each line as the machine writes it (`GET /v1/machines/{name}/logs/{log}`). A machine
/// keeps its logs, so reading never needs it to have run anything here.
pub(crate) async fn machine_log(
    ctx: &Context,
    name: &str,
    q: &LogQuery,
) -> Result<ExitCode, Error> {
    if let LogName::Calcifer = q.log {
        if !name.eq_ignore_ascii_case("local") {
            return Err(Error::new(
                Kind::Usage,
                "log_not_kept",
                format!("Calcifer logs are local; {name} has none"),
            )
            .next("cozy machine logs local calcifer"));
        }
        return calcifer_log(ctx, q).await;
    }
    api::calcifer::local_usable(name)?;
    let mut path = format!("{}/logs/{}", crate::machine::route(name)?, q.log.as_str());
    if let Some(window) = q.since {
        let at = Timestamp::now().saturating_sub(window).unwrap_or_default();
        path += &format!("?since_ms={}", at.as_millisecond());
    }
    let calcifer = ctx.calcifer().await?;
    if !q.follow {
        let sep = if path.contains('?') { '&' } else { '?' };
        let text = calcifer.text(&format!("{path}{sep}lines={}", q.lines)).await?;
        for line in text.lines().filter(|l| !l.is_empty()) {
            print_log_line(ctx, name, q.log, line);
        }
        if !text.lines().any(|l| !l.is_empty()) {
            output::say(
                ctx,
                &format!("{name} has logged nothing in its {} log", q.log.as_str()),
            );
        }
        return Ok(ExitCode::SUCCESS);
    }
    let mut lines = calcifer.follow_log(&path, q.lines as u64);
    loop {
        tokio::select! {
            _ = crate::util::interrupt() => return Ok(ExitCode::SUCCESS),
            batch = lines.next() => {
                for line in batch?.text.lines().filter(|l| !l.is_empty()) {
                    print_log_line(ctx, name, q.log, line);
                }
            }
        }
    }
}

fn stamp(line: &str) -> Option<Timestamp> {
    let word = line.split_whitespace().next()?;
    word.parse().ok().or_else(|| {
        let seconds: f64 = word.parse().ok()?;
        Timestamp::from_millisecond((seconds * 1000.0) as i64).ok()
    })
}

fn log_line_event(machine: &str, log: LogName, line: &str) -> output::TypedEvent<serde_json::Value> {
    output::TypedEvent {
        kind: "machine.log",
        payload: json!({
            "machine": machine,
            "log": log.as_str(),
            "text": line,
        }),
    }
}

fn print_log_line(ctx: &Context, machine: &str, log: LogName, line: &str) {
    if ctx.json {
        output::ndjson(&log_line_event(machine, log, line));
    } else {
        println!("{line}");
    }
}

/// Calcifer's closed health log (`health.log`), read from its file: there whether or not Calcifer
/// is, its newest `lines` from the last `since`. Followed, each line as it is written, woken by a
/// watch on its directory (`tail -F`, across a rotation to `health.log.1`).
async fn calcifer_log(ctx: &Context, q: &LogQuery) -> Result<ExitCode, Error> {
    let log_dir = ctx.home.logs_dir();
    let path = ctx.home.calcifer_health();
    if !path.exists() {
        return Err(Error::new(
            Kind::NotFound,
            "log_not_found",
            format!(
                "Calcifer log not found: {}",
                path.display()
            ),
        )
        .next("cozy doctor"));
    }
    let unreadable = |e: &dyn std::fmt::Display| {
        Error::new(
            Kind::Internal,
            "log_unreadable",
            format!("{}: {e}", path.display()),
        )
    };
    let log = Log::rotated(log_dir, "health.log");
    let start = Start::Last(q.lines as u64);
    // Lines before `since` are skipped up to the first one stamped at or after it.
    let mut cutoff = q
        .since
        .map(|window| Timestamp::now().saturating_sub(window).unwrap_or_default());
    let mut emit = |text: &str| {
        for line in text.lines().filter(|l| !l.is_empty()) {
            if let Some(at) = cutoff {
                if stamp(line).is_none_or(|stamped| stamped < at) {
                    continue;
                }
                cutoff = None;
            }
            print_log_line(ctx, "local", LogName::Calcifer, line);
        }
    };
    if !q.follow {
        emit(&log.read(start).map_err(|e| unreadable(&e))?);
        return Ok(ExitCode::SUCCESS);
    }
    let follow = log
        .follow(start)
        .map_err(|e| match e.is_unsupported() {
            true => Error::new(Kind::Unavailable, "log_follow_unsupported", e.to_string()),
            false => unreadable(&e),
        })?;
    // Dropped after `batches`: the follower, woken, finds no reader.
    let _leave = follow.on_leave();
    let (sender, mut batches) = tokio::sync::mpsc::channel(16);
    let reading = tokio::task::spawn_blocking(move || {
        follow.run(
            |batch| sender.blocking_send(batch).is_ok(),
            || !sender.is_closed(),
        )
    });
    loop {
        tokio::select! {
            _ = crate::util::interrupt() => return Ok(ExitCode::SUCCESS),
            batch = batches.recv() => match batch {
                Some(batch) => emit(&batch.text),
                None => {
                    return match reading.await {
                        Ok(Err(e)) => Err(unreadable(&e)),
                        _ => Ok(ExitCode::SUCCESS),
                    };
                }
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct LogsCli {
        #[command(flatten)]
        query: LogQuery,
    }

    #[test]
    fn log_query_since_accepts_unified_duration_units() {
        for (raw, secs) in [("90s", 90), ("30m", 1800), ("2h", 7200), ("7d", 7 * 86_400), ("2w", 2 * 604_800)] {
            let parsed = LogsCli::try_parse_from(["logs", "--since", raw]).unwrap();
            assert_eq!(parsed.query.since, Some(SignedDuration::from_secs(secs)));
        }
    }

    #[test]
    fn machine_log_ndjson_includes_type_discriminator() {
        let line = output::format_ndjson(&log_line_event("local", LogName::Engine, "hello"));
        assert!(!line.contains('\n'));
        let parsed: serde_json::Value = serde_json::from_str(&line).unwrap();
        assert_eq!(parsed["type"], "machine.log");
        assert_eq!(parsed["machine"], "local");
        assert_eq!(parsed["log"], "engine");
        assert_eq!(parsed["text"], "hello");
    }
}
