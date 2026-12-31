//! `cozy run ls`: every run, newest first: a short table or JSON (`--full`: every column and field).
use std::process::ExitCode;

use api::{
    calcifer::{Kind as RunKind, Run, RunList, Status},
    error::Error,
};
use serde::Serialize;

use super::follow;
use crate::{Context, calcifer_client::Client, output};

const HEADERS: [&str; 7] = ["RUN", "TARGET", "PROJECT", "MACHINE", "STATUS", "PROGRESS", "TIME"];
/// The newest runs a list shows unless `--limit` says otherwise.
const SHOWN: u64 = 20;
/// What `--json` keeps of a run in a list (`--full`: all of it): the table's facts, by the record's names.
pub(crate) const FIELDS: &[&str] = &[
    "older", "machine", "unreadable", "runs.id", "runs.number", "runs.name", "runs.kind", "runs.target", "runs.project", "runs.project_id", "runs.machine",
    "runs.gpu_width", "runs.status", "runs.retry", "runs.queue_position", "runs.waiting", "runs.progress", "runs.stalled", "runs.reason.code",
    "runs.reason.message", "runs.created_at_ms", "runs.accepted_at_ms", "runs.started_at_ms", "runs.settled_at_ms",
    "runs.execution_ms", "others.id", "others.name", "others.machine_number", "others.target", "others.machine", "others.gpu_width", "others.status",
    "others.machine_state", "others.waiting", "others.reason.code", "others.reason.message", "others.accepted_at_ms",
    "others.started_at_ms", "others.settled_at_ms",
];
/// A target or progress is one table cell; `cozy run watch` has it whole.
const CELL: usize = 72;

/// `GET /v1/runs`' filters.
#[derive(Clone, Debug, Default, Serialize)]
pub(crate) struct Query {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub package: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub machine: Option<String>,
    /// A project's id or name: only its runs.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub before: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub limit: Option<u64>,
}

pub(crate) async fn exec(ctx: &Context, mut query: Query) -> Result<ExitCode, Error> {
    let limit = query.limit.unwrap_or(SHOWN);
    query.limit = (limit > 0).then_some(limit);
    let list = runs(ctx, &query).await?;
    if ctx.json {
        output::view(ctx, &list, FIELDS)?;
        return Ok(ExitCode::SUCCESS);
    }
    for run in &list.unreadable {
        println!("left out {run}");
    }
    let listed: Vec<&Run> = list.runs.iter().chain(&list.others).collect();
    if listed.is_empty() {
        let only = query.status.is_some() || query.package.is_some() || query.machine.is_some();
        match (only, &query.project) {
            (true, _) => println!("runs: none match"),
            (false, Some(_)) => {
                println!("runs: none in this project");
                output::next(ctx, &["cozy run ls --all"]);
            }
            (false, None) => println!("runs: none"),
        }
        return Ok(ExitCode::SUCCESS);
    }
    table(ctx, &listed, query.project.is_none()).print();
    if list.older > 0 {
        let own = listed.len() - list.others.len();
        println!("{own} newest of {}: cozy run ls --limit 0 lists them all", own as u64 + list.older);
    }
    if let Some(machine) = list.machine.as_ref().filter(|_| !list.others.is_empty()) {
        println!("{machine}/N: sent by another client of this account; `cozy run watch {machine}/N` follows one");
    }
    Ok(ExitCode::SUCCESS)
}

/// The runs as a view prints them: what each is, where, how it stands and its time, then its
/// progress or why it ended, last as it is the one that varies; with `projects`, each one's. `--full`:
/// the live view's columns.
pub(crate) fn table(ctx: &Context, runs: &[&Run], projects: bool) -> output::Table {
    let rows = runs.iter().map(|run| row(run));
    if ctx.full {
        return rows.fold(output::Table::new(ctx, HEADERS), output::Table::row);
    }
    let columns: Vec<usize> = [0, 1, 2, 3, 4, 6, 5].into_iter().filter(|&i| projects || i != 2).collect();
    let table = output::Table::new(ctx, columns.iter().map(|&i| HEADERS[i]));
    rows.map(|cells| columns.iter().map(|&i| cells[i].clone()).collect::<Vec<_>>()).fold(table, output::Table::row)
}

/// The runs `query` asks for, page by page.
pub(crate) async fn runs(ctx: &Context, query: &Query) -> Result<RunList, Error> {
    let calcifer = ctx.calcifer().await?;
    runs_with(&calcifer, query).await
}

/// The runs `query` asks for, page by page, using an existing Calcifer client.
pub(crate) async fn runs_with(calcifer: &Client, query: &Query) -> Result<RunList, Error> {
    // Every run is a project's (cl-1028): `--all` is every project's.
    let projects = match &query.project {
        Some(project) => vec![project.clone()],
        None => known_projects(calcifer).await?,
    };
    let mut out = RunList {
        runs: vec![],
        older: 0,
        machine: None,
        unreadable: vec![],
        others: vec![],
    };
    let mut page = Query {
        limit: Some(query.limit.unwrap_or(500).min(500)),
        ..query.clone()
    };
    for project in projects {
      page.before = query.before;
      let began = out.runs.len();
      loop {
        let list = match calcifer.runs(&project, &page).await {
            Err(error) if query.project.is_none() && skippable_project_error(&error.code) => continue_list(&mut out, error),
            other => other?,
        };
        let last = list.runs.last().map(|r| r.number);
        let more = list.older > 0;
        if list.machine.is_some() {
            out.machine = list.machine;
        }
        out.unreadable.extend(list.unreadable);
        out.runs.extend(list.runs);
        out.others.extend(list.others);
        let wanted = query
            .limit
            .is_none_or(|limit| ((out.runs.len() - began) as u64) < limit);
        match last {
            Some(number) if more && wanted => page.before = Some(number),
            _ => { out.older += list.older; break; },
        }
      }
    }
    out.runs.sort_by(|a, b| b.created_at_ms.cmp(&a.created_at_ms).then_with(|| a.project_id.cmp(&b.project_id)).then_with(|| b.number.cmp(&a.number)));
    if let Some(limit) = query.limit {
        out.older += out.runs.len().saturating_sub(limit as usize) as u64;
        out.runs.truncate(limit as usize);
    }
    Ok(out)
}

/// Per-project storage, lock, or schema-version refusals that must not abort a cross-project
/// (`--all` / global `cozy top`) run listing. Global errors (unreachable daemon, unknown
/// `--machine` filter, bad query, `state.db` failure) still propagate loudly.
fn skippable_project_error(code: &str) -> bool {
    matches!(
        code,
        "project_locked"
            | "project_busy"
            | "project_unknown"
            | "project_out_of_reach"
            | "project_copy"
            | "project_acting"
            | "project_transition"
            | "project_not_open"
            | "project_view_changed"
            | "project_view_unavailable"
            | "project_storage_pending"
            | "project_db_version"
            | "project_db_invalid"
            | "project_db"
            | "project_shut"
            | "disk_failed"
            | "project_format_unsupported"
            | "project_crdt"
            | "project_journal"
            | "project_io"
            | "project_identity"
            | "project_not_found"
            | "project_gone"
            | "project_folder_private"
            | "project_permission"
            | "project_path"
            | "project_ownership_unavailable"
            | "file_held"
            | "vault_locked"
            | "vault_busy"
            | "vault_database"
            | "vault_identity"
            | "vault_io"
            | "vault_journal"
            | "vault_key"
            | "vault_verify"
            | "vault_copy"
            | "vault_root"
            | "vault_symlink"
            | "vault_file_type"
            | "vault_nested_project"
            | "vault_provider"
            | "vault_runtime"
            | "vault_dependency_missing"
            | "vault_cleanup_pending"
    )
}

/// Every project Calcifer knows, page by page: its index answers at most 1000 at once.
async fn known_projects(calcifer: &crate::calcifer_client::Client) -> Result<Vec<String>, Error> {
    let mut ids: Vec<String> = vec![];
    loop {
        let mut page = vec![("limit", "1000".to_owned())];
        page.extend(ids.last().map(|last| ("before", last.clone())));
        let known: api::calcifer::project::Projects = calcifer.get_query("/v1/projects", &page).await?;
        let more = known.older > 0 && !known.projects.is_empty();
        ids.extend(known.projects.into_iter().map(|project| project.id));
        if !more {
            return Ok(ids);
        }
    }
}

/// A locked, missing, or unreadable project scope is reported in `unreadable` without aborting
/// the cross-project listing.
fn continue_list(out: &mut RunList, error: Error) -> RunList {
    out.unreadable.push(error.into_message());
    RunList { runs: vec![], older: 0, machine: None, unreadable: vec![], others: vec![] }
}

/// Whether `run` is one `query` lists: its state, package and machine.
pub(crate) fn matches(query: &Query, run: &Run) -> bool {
    let status = serde_json::to_value(run.status).ok();
    let state = query
        .status
        .as_ref()
        .is_none_or(|s| status.as_ref().and_then(|v| v.as_str()) == Some(s.as_str()));
    let package = query
        .package
        .as_ref()
        .is_none_or(|p| run.target.starts_with(p.as_str()));
    let machine = query
        .machine
        .as_ref()
        .is_none_or(|m| run.machine.as_ref() == Some(m));
    let named = |p: &String| run.project_id.as_ref() == Some(p) || run.project.as_ref().is_some_and(|name| name.eq_ignore_ascii_case(p));
    let project = query.project.as_ref().is_none_or(named);
    state && package && machine && project
}

/// `text` cut to one cell's width.
fn clip(text: String) -> String {
    match text.chars().count() > CELL {
        true => format!("{}…", text.chars().take(CELL - 1).collect::<String>()),
        false => text,
    }
}

/// A target cut to one cell, its `@version` always kept.
fn clip_target(target: String) -> String {
    let Some(at) = target.rfind('@').filter(|_| target.chars().count() > CELL) else {
        return clip(target);
    };
    let version = &target[at..];
    let keep = CELL.saturating_sub(version.chars().count() + 1);
    format!("{}…{version}", target[..at].chars().take(keep).collect::<String>())
}

fn row(run: &Run) -> Vec<String> {
    vec![
        super::handle(run),
        target(run),
        run.project.clone().unwrap_or_else(|| "—".into()),
        run.machine.clone().unwrap_or_else(|| "—".into()),
        status(run),
        progress(run),
        time(run),
    ]
}

/// What it runs, as a list shows it: first-party `_/` dropped via canonical `PackageTarget`
/// formatting, third-party `org/package/function` preserved, and its kind first when not a call.
pub(crate) fn target(run: &Run) -> String {
    let mut target = api::target::display_target(&run.target);
    if run.kind != RunKind::Call {
        target = format!("{} {target}", run.kind.as_str());
    }
    clip_target(target)
}

/// How it stands: its place in its machine's queue, else its status.
pub(crate) fn status(run: &Run) -> String {
    match run.queue_position {
        Some(n) => format!("queue: {n}"),
        None => follow::status(run),
    }
}

/// Its progress while it goes, or why it ended; empty when there's nothing to say.
pub(crate) fn progress(run: &Run) -> String {
    // Waiting on a download or an install it says so, in line or not (cl-1205, cl-1218). In line for anything else, it says what for.
    let waits = run.progress.as_ref().is_some_and(|progress| !progress.waiting_on.is_empty());
    let progress = match (run.status, &run.progress) {
        _ if run.queue_position.is_some() && !waits => run.waiting.clone().unwrap_or_default(),
        (Status::InProgress, Some(p)) => {
            let mut shown = match p.done_fraction {
                Some(f) => format!("{} {}%", p.stage, output::percent(f)),
                None => p.stage.clone(),
            };
            if let Some(left) = follow::left(p) {
                shown = format!("{shown} · {left}");
            }
            let shown = match (&run.stalled, follow::still(p)) {
                (Some(stalled), _) => format!("{shown} · {}", follow::stalled_words(stalled)),
                (None, Some(still)) => format!("{shown} · no progress for {}", output::span(still)),
                (None, None) => shown,
            };
            // What it waits on says first (an update waiting for the runs in flight).
            match &run.waiting {
                Some(waiting) => format!("{waiting} · {shown}"),
                None => shown,
            }
        }
        (Status::InProgress, None) => {
            let shown = run.waiting.clone().or_else(|| run.machine_state.clone()).unwrap_or_default();
            match &run.stalled {
                Some(stalled) => format!("{shown} · {}", follow::stalled_words(stalled)),
                None => shown,
            }
        }
        (Status::Failed | Status::Canceled, _) => run.reason.as_ref().map(|r| r.message.clone()).unwrap_or_default(),
        _ => String::new(),
    };
    // Sent again, its machine lost or its GPU failed (cl-1173): which attempt, and why, while it goes.
    let progress = match run.retry.as_ref().filter(|_| matches!(run.status, Status::Queued | Status::InProgress)) {
        Some(retry) if progress.is_empty() => retry.to_string(),
        Some(retry) => format!("{retry} · {progress}"),
        None => progress,
    };
    clip(progress.split_whitespace().collect::<Vec<_>>().join(" "))
}

/// Its own time, never its queue's: since it began executing, then its execution's total.
fn time(run: &Run) -> String {
    let seconds = |ms: u64| crate::util::seconds_ms(ms.min(i64::MAX as u64) as i64);
    match (run.status, run.execution_ms, run.started_at_ms) {
        (Status::InProgress, _, Some(at)) => seconds(crate::util::now_ms_u64().saturating_sub(at.max(0) as u64)),
        (Status::InProgress | Status::Queued, ..) => "—".into(),
        (_, Some(ms), _) => seconds(ms),
        (_, None, Some(at)) => run.settled_at_ms.map_or_else(|| "—".into(), |end| seconds(end.saturating_sub(at).max(0) as u64)),
        _ => "—".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_list_view_preserves_run_gpu_width_without_full() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = Context::new(
            true,
            false,
            false,
            api::config::Loaded {
                config: Default::default(),
                home: platform::paths::Home::under(dir.path()),
                user_home: dir.path().to_path_buf(),
                warnings: vec![],
            },
            output::Term::detect(),
        );
        let run: Run = serde_json::from_value(serde_json::json!({
            "id": "run-bg-2gpu",
            "number": 7,
            "name": "PRJ-7",
            "kind": "call",
            "target": "_/ltx-2.5/generate@0.4.0",
            "hub": "https://tensorhub.com",
            "machine": "pod-2gpu",
            "status": "in_progress",
            "created_at_ms": 1000,
            "gpu_width": 2
        }))
        .unwrap();
        let list = RunList {
            runs: vec![run],
            older: 0,
            machine: Some("pod-2gpu".into()),
            unreadable: vec![],
            others: vec![],
        };
        let rendered = output::json_view(&ctx, &list, FIELDS).unwrap();
        let doc: serde_json::Value = serde_json::from_str(&rendered).unwrap();
        assert_eq!(doc.pointer("/runs/0/gpu_width"), Some(&serde_json::json!(2)));
        assert_eq!(doc.pointer("/runs/0/id"), Some(&serde_json::json!("run-bg-2gpu")));
        output::view(&ctx, &list, FIELDS).unwrap();
    }
}
