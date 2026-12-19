//! `cozy machine replay <from-seq>`: deterministic CPU replay of `Engine::NodeScheduler`'s
//! append-only SQLite event log (`cl-1443`).
use std::{path::PathBuf, process::ExitCode};

use api::{
    error::{Error, Kind},
    machine::SchedulerReplayReport,
};

use super::route;
use crate::{Context, output};

pub(crate) async fn exec(
    ctx: &Context,
    from_seq: u64,
    machine: &str,
    to_seq: Option<u64>,
    log: Option<PathBuf>,
) -> Result<ExitCode, Error> {
    if let Some(path) = log {
        return Err(Error::new(
            Kind::Usage,
            "offline_replay_requires_cozy",
            format!(
                "offline replay of {} must be invoked via `cozy machine replay {from_seq} --log {}`",
                path.display(),
                path.display()
            ),
        ));
    }
    let calcifer = ctx.calcifer().await?;
    let base = route(machine)?;
    let mut path = format!("{base}/scheduler/replay?from_seq={from_seq}");
    if let Some(to) = to_seq {
        path.push_str(&format!("&to_seq={to}"));
    }
    let report: SchedulerReplayReport = calcifer.get(&path).await?;
    if ctx.json {
        output::json(&report);
        return Ok(ExitCode::SUCCESS);
    }
    println!(
        "replayed {} events on {machine} (from_seq={}, to_seq={:?}) -> {} commands | state_sha256={}",
        report.replayed_events,
        report.from_seq,
        report.to_seq,
        report.commands_emitted,
        report.final_state_sha256
    );
    println!(
        "gpus: healthy={} out={} | jobs: active={} queued={} | comms: live={} | stale_rejected={}",
        report.healthy_gpus,
        report.out_gpus,
        report.active_jobs,
        report.queued_jobs,
        report.live_nccl_comms,
        report.stale_events_rejected
    );
    for line in &report.command_names {
        println!("  {line}");
    }
    Ok(ExitCode::SUCCESS)
}
