//! `cozy machine ls` and `show`: Calcifer's picture of every machine, which never waits on a Hub.
use std::{
    io::{self, Write},
    process::ExitCode,
};

use api::{
    calcifer::{ClientRun, GpuReading, GpuUse, LiveRentals, LiveRun, Machine, MachineKind, MachineList, MachineState, MachineStatus, Operation, Rental, usd_an_hour},
    error::Error,
};

use super::{Notices, clock, now_ms, reader, usd};
use crate::{Context, output, run};

const IDLE_RULE: &str = "Rentals end themselves after 15 minutes idle (no queued or running work).";

pub(crate) const HEADERS: [&str; 11] = [
    "MACHINE", "KIND", "GPUS", "FAMILY", "STATE", "$/HOUR", "SPENT", "UPTIME", "RUNNING", "QUEUED",
    "ENDS",
];

/// What `--json` keeps of a machine in a list (`--full`: all of it): the table's facts, by the record's names.
pub(crate) const FIELDS: &[&str] = &[
    "rentals", "unanswered", "signed_out", "machines.name", "machines.placeholder", "machines.kind", "machines.state", "machines.hub", "machines.rental_id",
    "machines.alias", "machines.unverified", "machines.broken", "machines.unreachable", "machines.boot", "machines.reason", "machines.end_failed",
    "machines.running", "machines.queued", "machines.rental.sku", "machines.rental.accelerator", "machines.rental.gpus",
    "machines.rental.usd_micros_per_hour", "machines.rental.spend_usd_micros", "machines.rental.spend_basis",
    "machines.rental.rented_at_ms", "machines.status.version", "machines.status.phase", "machines.status.executor_backend", "machines.status.gpus.index",
    "machines.status.gpus.name", "machines.status.gpus.memory_bytes", "machines.status.idle_deadline_ms", "machines.held", "machines.unheld",
    "machines.status.others", "machines.status.ssh_sessions", "machines.status.kept_alive_ms",
];
/// The columns of `HEADERS` a view shows without `--full`.
const SHOWN: [usize; 8] = [0, 1, 2, 4, 5, 6, 8, 10];

pub(crate) async fn list(ctx: &Context) -> Result<ExitCode, Error> {
    let mut query = reader(ctx).await;
    query.push(("refresh", "true".into()));
    let list: MachineList = ctx.calcifer().await?.get_query("/v1/machines", &query).await?;
    let result = print(ctx, &list, &mut anstream::stdout().lock());
    match result {
        // The usual JSON refusal uses stdout, which has just failed.
        Err(error) if ctx.json && error.code == "stdout_write" => Ok(output::refuse(false, &error)),
        other => other,
    }
}

fn print(ctx: &Context, list: &MachineList, out: &mut impl Write) -> Result<ExitCode, Error> {
    let written = if ctx.json {
        let document = output::json_view(ctx, list, FIELDS)?;
        writeln!(out, "{document}")
    } else {
        human(ctx, list, out)
    };
    output::stdout_result(written.and_then(|()| out.flush()))
        .map_err(|error| Error::internal("stdout_write", format!("Could not write the machine list: {error}")))?;
    // A closed reader does not erase an independently unsuccessful lookup.
    Ok(if list.unanswered.is_empty() { ExitCode::SUCCESS } else { ExitCode::FAILURE })
}

/// What the rentals cost, a row per machine, then what to know of them.
fn human(ctx: &Context, list: &MachineList, out: &mut impl Write) -> io::Result<()> {
    let live = || {
        list.machines
            .iter()
            .filter(|m| m.state != MachineState::Ended)
    };
    let rentals = &list.rentals;
    if rentals.count > 0 {
        writeln!(
            out,
            "Rentals running: {} · {}/hour now{}",
            rentals.count,
            usd_an_hour(rentals.usd_micros_per_hour),
            accrued(rentals)
        )?;
    }
    for problem in &list.unanswered {
        writeln!(
            out,
            "hub {} did not answer: {}; its rentals may still be billing",
            problem.hub, problem.message
        )?;
    }
    for hub in &list.signed_out {
        let legacy = api::config::Origin::parse(hub).is_ok_and(|origin| {
            matches!(
                api::hub::DeviceKey::inspect(&origin.device_key(&ctx.home)),
                api::hub::DeviceKeyFile::LegacyEd25519
            )
        });
        match legacy {
            true => writeln!(
                out,
                "hub {hub}: {}; `{}`",
                api::hub::LEGACY_KEY_HINT,
                ctx.config.login(hub)
            )?,
            false => writeln!(out, "hub {hub}: not logged in; `{}`", ctx.config.login(hub))?,
        }
    }
    let rows = rows(ctx, list);
    if rows.is_empty() {
        writeln!(out, "machines: none")?;
        writeln!(out, "{}", output::next_line("cozy machine rent"))?;
    } else {
        let table = if ctx.full {
            rows.into_iter().fold(output::Table::new(ctx, HEADERS), output::Table::row)
        } else {
            let table = output::Table::new(ctx, SHOWN.map(|i| HEADERS[i]));
            rows.into_iter().map(|cells| SHOWN.map(|i| cells[i].clone())).fold(table, output::Table::row)
        };
        for line in table.lines() {
            writeln!(out, "{line}")?;
        }
    }
    if let Some(note) = super::local_note() {
        writeln!(out, "{note}")?;
    }
    for note in live().filter_map(unconfirmed) {
        writeln!(out, "{note}")?;
    }
    for note in live().filter_map(closing) {
        writeln!(out, "{note}")?;
    }
    for note in live().filter_map(end_failed) {
        writeln!(out, "{note}")?;
    }
    for note in live().filter_map(held) {
        writeln!(out, "{note}")?;
    }
    for m in live() {
        for note in Notices::default().fresh(m) {
            writeln!(out, "{}: {note}", m.called())?;
        }
        if unreachable_since(m).is_some() {
            writeln!(out, "{}: `cozy machine end {}` ends it", m.called(), m.handle())?;
        }
    }
    if rentals.count > 0 && ctx.full {
        writeln!(out, "{IDLE_RULE}")?;
    }
    Ok(())
}

pub(crate) fn rows(ctx: &Context, list: &MachineList) -> Vec<Vec<String>> {
    let live = list
        .machines
        .iter()
        .filter(|m| m.state != MachineState::Ended);
    live.map(|m| {
        let rental = m.rental.as_ref();
        vec![
            m.called().to_owned(),
            kind_cell(ctx, m),
            gpus_cell(m),
            family_cell(m.status.as_ref()),
            state_cell(m),
            rental.map_or("—".into(), |r| usd_an_hour(r.usd_micros_per_hour)),
            rental.map_or("—".into(), spent),
            uptime(m),
            m.running.to_string(),
            m.queued.to_string(),
            ends_cell(m),
        ]
    })
    .collect()
}

/// One machine: its record once (or JSON), with its GPUs' use now (cl-1191).
pub(crate) async fn show(ctx: &Context, name: &str) -> Result<ExitCode, Error> {
    let m: Machine = ctx.calcifer().await?.get_query(&super::route(name)?, &reader(ctx).await).await?;
    let gpus = gpu_use_now(ctx, &m).await;
    if ctx.json {
        let mut document = serde_json::to_value(&m).expect("a machine serializes");
        if let (Some(gpus), Some(fields)) = (&gpus, document.as_object_mut()) {
            fields.insert("gpu_use".into(), serde_json::to_value(gpus).expect("a reading serializes"));
        }
        output::json(&document);
        return Ok(ExitCode::SUCCESS);
    }
    record(ctx, &m, gpus.as_ref()).print(ctx);
    Ok(ExitCode::SUCCESS)
}

/// Its GPUs' use now, as the machine reads it; none from a machine not up, one whose Cozy (or this computer's Calcifer) is from
/// before it reported it, or one that didn't answer.
async fn gpu_use_now(ctx: &Context, m: &Machine) -> Option<GpuUse> {
    if m.state != MachineState::Ready {
        return None;
    }
    let path = format!("{}/gpus/now", super::route(&m.name).ok()?);
    ctx.calcifer().await.ok()?.get(&path).await.ok()
}

/// One GPU's reading as a line: busy, memory, power, heat, clock and what holds it back, each where the machine said it.
pub(crate) fn gpu_now(gpu: &GpuReading) -> String {
    let mut parts = vec![format!("{}% busy", gpu.busy_percent)];
    parts.push(match gpu.memory_total_bytes {
        0 => format!("{} in use", output::bytes(gpu.memory_used_bytes)),
        total => format!("{} of {}", output::bytes(gpu.memory_used_bytes), output::bytes(total)),
    });
    match (gpu.power_w, gpu.power_limit_w) {
        (Some(w), Some(limit)) => parts.push(format!("{w} of {limit} W")),
        (Some(w), None) => parts.push(format!("{w} W")),
        _ => {}
    }
    if let Some(c) = gpu.temperature_c {
        parts.push(format!("{c} °C"));
    }
    match (gpu.sm_mhz, gpu.sm_mhz_max) {
        (Some(mhz), Some(max)) => parts.push(format!("{mhz} of {max} MHz")),
        (Some(mhz), None) => parts.push(format!("{mhz} MHz")),
        _ => {}
    }
    parts.extend(throttle_words(&gpu.throttles).into_iter().map(str::to_owned));
    parts.join(" · ")
}

/// What holds a GPU back now, in plain words, each once.
pub(crate) fn throttle_words(throttles: &[String]) -> Vec<&'static str> {
    let mut words: Vec<&'static str> = throttles
        .iter()
        .filter_map(|name| match name.as_str() {
            "power_cap" => Some("power-limited"),
            "sw_thermal" | "hw_thermal" => Some("thermal: slowed to cool"),
            "hw_slowdown" => Some("hardware slowdown"),
            "power_brake" => Some("power brake"),
            _ => None,
        })
        .collect();
    words.dedup();
    words
}

/// `cozy machine show`'s record of `m`, printed once or drawn live, with its GPUs' use where it's known.
pub(crate) fn record(ctx: &Context, m: &Machine, gpus: Option<&GpuUse>) -> output::Record {
    let mut record = output::Record::new()
        .field("machine", m.called())
        .field("kind", kind(m))
        .field("state", state_cell(m));
    if let Some(alias) = m.alias.as_deref().filter(|a| *a != m.name) {
        record = record.field("alias", alias);
    }
    if let Some(hub) = ctx.other_hub(&m.hub) {
        record = record.field("hub", hub);
    }
    if let Some(id) = &m.rental_id {
        record = record.field("rental", id);
    }
    if let Some(address) = &m.address {
        record = record.field("address", address);
    }
    if let Some(fingerprint) = &m.fingerprint {
        record = record.field("fingerprint", fingerprint);
    }
    if m.kind == MachineKind::Local {
        let addrs: Vec<&str> = if !m.addresses.is_empty() {
            m.addresses.iter().map(String::as_str).collect()
        } else {
            m.reach.as_deref().into_iter().collect()
        };
        if !addrs.is_empty() && !m.peers.is_empty() {
            let names: Vec<&str> = m
                .peers
                .iter()
                .map(|p| if p.name.is_empty() { p.public_key.as_str() } else { p.name.as_str() })
                .collect();
            record = record.field(
                "access",
                format!("Reachable at {} by {}", addrs.join(", "), names.join(", ")),
            );
        } else if !addrs.is_empty() && m.pairing_open_until_ms.is_some() {
            record = record.field("access", format!("Reachable at {} (pairing)", addrs.join(", ")));
        } else {
            record = record.field("access", "This computer only");
        }
        if let Some(until_ms) = m.pairing_open_until_ms {
            let left = (until_ms - now_ms()).max(0);
            record = record.note(format!("Pairing open for {} more", clock(left)));
        }
        for peer in &m.peers {
            let label = if peer.name.is_empty() { &peer.public_key } else { &peer.name };
            let added = jiff::Timestamp::from_millisecond(peer.added_at_ms)
                .map(|ts| ts.strftime("%Y-%m-%d").to_string())
                .unwrap_or_else(|_| "unknown".into());
            record = record.field("peer", format!("{label} ({}, added {added})", peer.tier));
        }
    }
    if m.needs_pairing {
        record = record.note(format!(
            "Pair again: on {} run `cozy machine share`, here `cozy machine join`.",
            m.name
        ));
    }
    if let Some(r) = &m.rental {
        record = record
            .field("sku", &r.sku)
            .field("gpus", gpus_of_rental(r))
            .field("$/hour", usd_an_hour(r.usd_micros_per_hour))
            .field("spent", spent(r))
            .field("disk", format!("{} GB", r.disk_gb))
            .field(
                "rented",
                format!("{} ago", clock(now_ms() - r.rented_at_ms)),
            );
        if let Some(ended) = r.ended_at_ms {
            record = record.field("ended", format!("{} ago", clock(now_ms() - ended)));
        }
        if let Some(failure) = &r.failure {
            record = record.field("failure", failure);
        }
        if let Some(note) = &r.placement_note {
            record = record.field("placement", note);
        }
        if let Some(digest) = &r.base_worker_image_digest {
            record = record.field("image", digest);
        }
        if let Some(ssh) = &r.ssh {
            record = record.field("ssh", format!("{ssh} (cozy machine ssh {})", m.handle()));
        }
        if let Some(provider) = &r.provider {
            let at = r.datacenter.as_deref().map_or(String::new(), |d| format!(" {d}"));
            let drive = if r.nfs_drive { "mounted" } else { "none" };
            record = record.field("provider", format!("{provider}{at}")).field("nfs drive", drive);
        }
    }
    if let Some(since) = unreachable_since(m) {
        record = record.note(format!(
            "the Hub cannot reach it since {} ago, though its provider reports it running; \
             `cozy machine end {}` ends it",
            clock(now_ms() - since),
            m.handle()
        ));
    }
    if let Some(reason) = &m.reason {
        record = record.field("reason", reason);
    }
    if let Some(note) = held(m) {
        record = record.field("held", m.held.as_deref().unwrap_or_default()).note(note);
    }
    if let Some(note) = super::takes_no_encrypted(m) {
        record = record.note(note);
    }
    if m.state != MachineState::Ended {
        record = record.field("running", m.running).field("queued", m.queued);
    }
    // Its jobs (cl-1028): those going, and the newest ended of each job type and outcome.
    for job in &m.jobs {
        let (status, progress) = (run::list::status(job), run::list::progress(job));
        let said = if progress.is_empty() { status } else { format!("{status} · {progress}") };
        record = record.field(&format!("job {}", run::list::target(job)), said);
    }
    if let Some(why) = &m.unreachable {
        record = record.note(format!(
            "it did not answer just now ({why}); its facts are from its last report"
        ));
    }
    for (key, value) in m.operations.iter().map(operation_line) {
        record = record.field(&key, value);
    }
    match &m.status {
        Some(status) => {
            // What makes its runs slow now, red (cl-913).
            for line in status.slowed() {
                record = record.alarm("slow", line);
            }
            let readings = gpus.map_or(&[][..], |gpus| &gpus.gpus[..]);
            let now = |gpu: &GpuReading| (format!("GPU {} now", gpu.index), gpu_now(gpu));
            let fields = status_fields(status);
            let rc_after = fields.iter().rposition(|(key, _)| {
                matches!(
                    key.as_str(),
                    "version" | "platform" | "phase" | "executor" | "commit" | "runtime" | "tensorfs"
                )
            });
            for (idx, (key, value)) in fields.into_iter().enumerate() {
                // Each GPU's use now under its own line (cl-1191).
                let reading = readings.iter().find(|gpu| key == format!("GPU {}", gpu.index));
                record = record.field(&key, value);
                if let Some((key, value)) = reading.map(now) {
                    record = record.field(&key, value);
                }
                // A dev home's rental and the open RC (cl-922), beside its versions.
                if rc_after == Some(idx)
                    && let Some(rc) = &m.rc
                {
                    record = record.field("rc", format!("{} {}: {}", rc.rc, rc.state, rc.detail));
                }
            }
            // Read but not listed: recorded readings a test replays on a machine with none.
            for gpu in readings.iter().filter(|gpu| status.gpus.iter().all(|listed| listed.index != gpu.index)) {
                let (key, value) = now(gpu);
                record = record.field(&key, value);
            }
            // How long its GPUs stay busy with the runs it holds, as placement counts them (cl-1107).
            if let Some(until) = status.busy_until_ms.filter(|_| m.state != MachineState::Ended) {
                record = record.field("busy for", format!("about {}, as placement counts its runs", clock((until - now_ms()).max(0))));
            }
            if status.locked_projects > 0 {
                let said = format!("{} locked; results waiting in one aren't counted. It opens by itself when you use it", status.locked_projects);
                record = record.field("projects", said);
            }
            // The warm set: each member at its level, or what it holds instead and why.
            for item in &status.warm {
                let held = match item.holds.as_str() {
                    holds if holds.is_empty() || holds == item.level => item.level.clone(),
                    holds => format!("{}, holds {holds}: {}", item.level, item.held_back),
                };
                record = record.field(&format!("warm {}/{}", item.source, item.entrypoint), held);
            }
            // Opportunistically warm idle executors currently holding models in VRAM/RAM.
            for item in &status.node.resident {
                let gpus = item.gpus.iter().map(u32::to_string).collect::<Vec<_>>().join(",");
                let label = if gpus.is_empty() {
                    "resident".to_owned()
                } else {
                    format!("resident gpu {gpus}")
                };
                let shown: Vec<String> = item
                    .checkpoints
                    .iter()
                    .map(|ck| {
                        let s = ck.strip_prefix("sha256:").unwrap_or(ck.as_str());
                        s.get(..12).unwrap_or(s).to_owned()
                    })
                    .collect();
                record = record.field(&label, format!("{} ({})", shown.join(", "), item.level));
            }
            // Each predicted request, as far as the machine is ready for it (cl-1123).
            for item in &status.ahead {
                let ready = match &item.readiness {
                    Some(readiness) if readiness.reason.is_empty() => readiness.stage.clone(),
                    Some(readiness) => format!("{}: {}", readiness.stage, readiness.reason),
                    None => item.state.clone(),
                };
                record = record.field(&format!("ahead {}", item.id), ready);
            }
            record = record.field("ends", ends_cell(m));
        }
        None if m.state == MachineState::Ready => {
            record = record.note("the machine has not reported its status yet");
        }
        None => {}
    }
    if let Some(broken) = broken(m) {
        record = record.alarm("broken", broken);
    }
    if let Some(note) = closing(m) {
        record = record.note(note);
    }
    if let Some(note) = end_failed(m) {
        record = record.note(note);
    }
    if let Some(note) = unconfirmed(m) {
        record = record.note(note);
    }
    record
}

/// A download or install the machine does for runs, once however many wait on it (cl-1205): what it fetches, how far it is, at what
/// rate and how long it has left, and the runs waiting on it.
pub(crate) fn operation_line(operation: &Operation) -> (String, String) {
    let mut cells = vec![];
    let what = match (operation.release.is_empty(), operation.components.is_empty()) {
        (true, true) => String::new(),
        (false, true) => operation.release.clone(),
        (true, false) => operation.components.join(", "),
        (false, false) => format!("{}: {}", operation.release, operation.components.join(", ")),
    };
    cells.extend(Some(what).filter(|what| !what.is_empty()));
    cells.extend(Some(operation.stage.clone()).filter(|stage| !stage.is_empty()));
    if operation.bytes_total > 0 {
        cells.push(output::byte_progress(operation.bytes_done, operation.bytes_total, " of "));
    }
    if let Some(rate) = operation.bytes_per_s {
        cells.push(format!("{}/s", output::bytes(rate as u64)));
    }
    if let Some(left) = operation.eta_s {
        cells.push(format!("{} left", output::span(left)));
    }
    if operation.bytes_here > 0 {
        cells.push(format!("{} already on this machine", output::bytes(operation.bytes_here)));
    }
    // Which runs wait, as this reader may name them; the others counted (another project's, another client's).
    let runs = match operation.names.is_empty() {
        true => operation.runs.iter().map(u64::to_string).collect::<Vec<_>>(),
        false => operation.names.clone(),
    };
    let jobs = |n: u32| format!("{n} job{}", if n == 1 { "" } else { "s" });
    cells.extend(match (runs.is_empty(), operation.unnamed) {
        // What Calcifer does for no run.
        (true, 0) => None,
        (true, others) => Some(format!("for {}", jobs(others))),
        (false, 0) => Some(format!("for {}", runs.join(", "))),
        (false, others) => Some(format!("for {} and {} more", runs.join(", "), jobs(others))),
    });
    // The Hub's own package without its `_/`, as a run's target is said.
    (format!("{} {}", operation.kind, operation.subject.strip_prefix("_/").unwrap_or(&operation.subject)).trim_end().to_owned(), cells.join(" · "))
}

/// A run the machine holds: its state there, target, stage and why it waits. One whose record
/// here ended is an executor left behind; a locked project's, its state alone (cl-1130).
fn live_run(held: &LiveRun) -> (String, String) {
    if held.locked {
        return ("a locked project's run".into(), held.state.clone());
    }
    let Some(run) = &held.run else {
        return (format!("run {}", held.id), format!("{}; no record of it here", held.state));
    };
    let progress = Some(run::list::progress(run)).filter(|p| !p.is_empty()).unwrap_or_else(|| held.waiting.clone());
    let cells = [held.state.clone(), run::list::target(run), progress];
    let mut cell = cells.into_iter().filter(|c| !c.is_empty()).collect::<Vec<_>>().join(" · ");
    if run::settled(run) {
        cell += &format!("; {} here, left behind on the machine", run::list::status(run));
    }
    (format!("run {}", run::handle(run)), cell)
}

/// A run another computer sent there, as the machine says it (cl-1193): what it runs, for which computer, how far it is.
fn other_run(other: &ClientRun) -> (String, String) {
    let from = match other.client.as_str() {
        "" => "another computer",
        client => client,
    };
    let function = match other.function.as_str() {
        "" => "an encrypted project's run",
        function => function,
    };
    let mut cells = vec![if other.running { "running" } else { "queued" }.to_owned(), function.to_owned()];
    match other.steps {
        0 if !other.stage.is_empty() => cells.push(other.stage.clone()),
        0 => {}
        steps => cells.push(format!("{} {}/{steps}", other.stage, other.step).trim_start().to_owned()),
    }
    if let Some(at) = other.started_at_ms.filter(|_| other.running) {
        cells.push(format!("{} in", clock(now_ms() - at)));
    }
    if other.bytes_left > 0 {
        cells.push(format!("{} of {} to download", crate::output::bytes(other.bytes_left), other.models.join(", ")));
    }
    (format!("run from {from}"), cells.join(" · "))
}

/// What a machine reports of itself, one fact per line, GPUs by number.
pub(crate) fn status_fields(status: &MachineStatus) -> Vec<(String, String)> {
    let mut fields = vec![
        (
            "version".into(),
            match status.node.dev {
                true => format!("{} (dev)", status.node.version),
                false => status.node.version.clone(),
            },
        ),
        ("platform".into(), status.node.platform.clone()),
        ("phase".into(), status.node.phase.as_str().into()),
    ];
    if !status.node.executor_backend.is_empty() {
        fields.push(("executor".into(), status.node.executor_backend.clone()));
    }
    if status.node.has_capability(api::calcifer::node_cap::REMOTE_BUILD) {
        fields.push(("remote build".into(), "supported".into()));
        fields.push(("engine sha256".into(), status.node.engine_sha256.clone()));
        fields.push(("executor sha256".into(), status.node.executor_sha256.clone()));
    }
    if !status.update.is_empty() {
        fields.push(("update".into(), status.update.clone()));
    }
    for stuck in &status.node.stuck {
        let wchan = Some(&stuck.wchan).filter(|w| !w.is_empty()).map(|w| format!(" in {w}")).unwrap_or_default();
        let gpus = match stuck.gpus.as_slice() {
            [] => String::new(),
            gpus => format!(
                "; GPU {} out of service, {} of it held, until it exits",
                gpus.iter().map(u32::to_string).collect::<Vec<_>>().join(", "),
                crate::output::bytes(stuck.gpu_bytes)
            ),
        };
        fields.push((
            "waiting on".into(),
            format!(
                "pid {} ({}), killed {} ago, stuck in the kernel (D state{wchan}): it holds what it held until the kernel lets it exit{gpus}",
                stuck.pid, stuck.command, clock(now_ms() - stuck.since_unix_ms)
            ),
        ));
    }
    if !status.node.commit.is_empty() {
        fields.push(("commit".into(), status.node.commit.clone()));
    }
    if status.gpus.is_empty() {
        fields.push(("gpus".into(), "none that Cozy can use".into()));
    }
    for gpu in &status.gpus {
        let mut cell = format!("{} · {} GiB", gpu.name, gpu.memory_bytes >> 30);
        for part in [&gpu.family, &gpu.memory_class].into_iter().flatten() {
            cell += &format!(" · {part}");
        }
        if !gpu.driver.is_empty() {
            cell += &format!(" · driver {}", gpu.driver);
        }
        if !gpu.out_of_service.is_empty() {
            cell += &format!(" · out of service: {}", gpu.out_of_service);
        }
        fields.push((format!("GPU {}", gpu.index), cell));
    }
    // A process that never leaves the kernel holds its GPUs until the computer restarts (cl-935).
    if !status.gpus.is_empty() && status.gpus.iter().all(|g| !g.out_of_service.is_empty()) {
        fields.push(("no gpu serves".into(), "none is in service: if that lasts, `cozy machine end` this machine, and `cozy machine rent` rents another".into()));
    }
    // Beside each card's own size, so a limited card is not mistaken for a smaller one.
    let limited: Vec<_> = status.gpus.iter().filter(|g| g.memory_limit_bytes > 0).collect();
    if let Some(first) = limited.first() {
        let cards: Vec<String> = limited.iter().map(|g| format!("GPU {}'s {} GiB", g.index, g.memory_bytes >> 30)).collect();
        let limit = crate::output::bytes(first.memory_limit_bytes);
        fields.push(("gpu memory limit".into(), format!("{limit} of {}", cards.join(", "))));
    }
    if status.disk_total_bytes > 0 {
        fields.push((
            "disk free".into(),
            format!(
                "{:.1} of {:.1} GiB",
                status.disk_free_bytes as f64 / (1u64 << 30) as f64,
                status.disk_total_bytes as f64 / (1u64 << 30) as f64
            ),
        ));
        // What fills it, so a full machine says what: the rest is other (the image).
        let kinds = [("models", status.disk_models_bytes), ("package environments", status.disk_environments_bytes), ("Runtime", status.disk_runtime_bytes), ("run files", status.disk_runs_bytes)];
        let measured: u64 = kinds.iter().map(|(_, bytes)| bytes).sum();
        if measured > 0 {
            let strassen = super::is_strassen(status);
            let other = (status.disk_total_bytes.saturating_sub(status.disk_free_bytes)).saturating_sub(measured);
            let parts: Vec<String> = kinds
                .into_iter()
                .filter(|(kind, bytes)| {
                    if *bytes > 0 {
                        return true;
                    }
                    if *kind == "run files" {
                        return false;
                    }
                    !(strassen && matches!(*kind, "package environments" | "Runtime"))
                })
                .chain([("other", other)])
                .map(|(kind, bytes)| match status.disk_budget_bytes {
                    most if most > 0 && kind == "models" => format!("{kind} {} of the {} they may take", crate::output::bytes(bytes), ::api::room::bytes(most)),
                    _ => format!("{kind} {}", crate::output::bytes(bytes)),
                })
                .collect();
            fields.push(("disk use".into(), parts.join(" · ")));
        }
    }
    // Each download and install once, then the runs, a run waiting on one saying so (cl-1205).
    fields.extend(status.activity.iter().map(operation_line));
    fields.extend(status.runs.iter().map(live_run));
    fields.extend(status.others.iter().map(other_run));
    if status.node.ssh_sessions > 0 {
        fields.push(("ssh sessions".into(), format!("{} open", status.node.ssh_sessions)));
    }
    if let Some(at) = status.kept_alive_ms {
        fields.push(("kept alive".into(), format!("by a keepalive {} ago", clock(now_ms() - at))));
    }
    if !status.node.mode.is_empty() {
        fields.push(("mode".into(), status.node.mode.clone()));
    }
    if !status.node.driver_floor.is_empty() {
        let old: Vec<String> = status
            .gpus
            .iter()
            .filter(|gpu| older(&gpu.driver, &status.node.driver_floor))
            .map(|gpu| {
                format!(
                    "GPU {}'s driver {} is older: update it",
                    gpu.index, gpu.driver
                )
            })
            .collect();
        let floor = match old.is_empty() {
            true => format!("{} (met)", status.node.driver_floor),
            false => format!("{}; {}", status.node.driver_floor, old.join("; ")),
        };
        fields.push(("driver floor".into(), floor));
    }
    fields.extend(status.node.gpu_problems.iter().map(|problem| ("GPU problem".to_owned(), problem.clone())));
    fields
}

/// Whether driver `version` is older than `floor`, by their dotted numbers; unreadable is not.
fn older(version: &str, floor: &str) -> bool {
    let parts =
        |v: &str| -> Option<Vec<u32>> { v.trim().split('.').map(|p| p.parse().ok()).collect() };
    matches!((parts(version), parts(floor)), (Some(v), Some(f)) if v < f)
}

fn kind(m: &Machine) -> &'static str {
    match m.kind {
        MachineKind::Local => "local",
        MachineKind::Peer => "peer",
        MachineKind::Rental => "rental",
        MachineKind::Unknown => "unknown",
    }
}

/// Its rental came back with another certificate, and its person hasn't used it as a new machine yet.
fn came_back(m: &Machine) -> bool {
    m.broken.as_ref().is_some_and(|broken| broken.code == "machine_changed")
}

pub(crate) fn state_cell(m: &Machine) -> String {
    let mut cell = match m.state {
        MachineState::Ready | MachineState::Booting if came_back(m) => "came back as a new machine".into(),
        MachineState::Ready | MachineState::Booting if m.broken.is_some() => format!("broken: {}", m.broken.as_ref().map_or("", |b| b.code.as_str())),
        MachineState::Booting => match &m.boot {
            Some(boot) => format!("booting · {boot}"),
            None => "booting".into(),
        },
        MachineState::Ready => match unreachable_since(m) {
            Some(since) => format!(
                "unreachable from the Hub since {} ago",
                clock(now_ms() - since)
            ),
            None => "ready".into(),
        },
        MachineState::Ending => match &m.reason {
            Some(reason) => format!("ending: {reason}"),
            None => "ending".into(),
        },
        MachineState::Ended => "ended".into(),
        MachineState::Stopped => "stopped · starts when used".into(),
        MachineState::Unknown => "unknown".into(),
    };
    if m.unverified {
        cell += " (unverified)";
    }
    if m.state != MachineState::Ended && m.status.as_ref().is_some_and(|status| !status.slowed().is_empty()) {
        cell += " · slow";
    }
    if let Some(stuck) = m.status.as_ref().map(|status| status.node.stuck.len()).filter(|n| *n > 0 && m.state != MachineState::Ended) {
        cell += &format!(" · {stuck} stuck");
    }
    match m.unreachable_since_ms {
        Some(at) if m.state == MachineState::Ready && unreachable_since(m).is_none() && !came_back(m) => {
            cell += &format!(" (unreachable for {})", clock(now_ms() - at))
        }
        _ => {}
    }
    match (&m.held, &m.unheld) {
        _ if m.state == MachineState::Ended => {}
        (Some(_), Some(_)) => cell += " · held, runs other software",
        (Some(_), None) => cell += " · held",
        _ => {}
    }
    cell
}

/// What a machine an update by hand pinned keeps, or what it runs instead (cl-1196), and the command that lets it follow again
/// (cl-952, cl-1029).
fn held(m: &Machine) -> Option<String> {
    let held = m.held.as_deref()?;
    let (called, handle) = (m.called(), m.handle());
    Some(match &m.unheld {
        Some(runs) => format!("{called}: runs {runs}, though held by hand on {held}; `cozy machine update {handle}` lets it follow again"),
        None => format!(
            "{called}: held by hand on {held}: it moves to neither the open RC nor a package's floor; `cozy machine update {handle}` lets it follow again"
        ),
    })
}

/// The GPUs as the machine reports them, else as the rental was bought.
pub(crate) fn gpus_cell(m: &Machine) -> String {
    match (&m.status, &m.rental) {
        (Some(status), _) if !status.gpus.is_empty() => {
            format!("{}× {}", status.gpus.len(), status.gpus[0].name)
        }
        (_, Some(rental)) => gpus_of_rental(rental),
        _ => "—".into(),
    }
}

fn gpus_of_rental(r: &Rental) -> String {
    if r.gpus == 0 || r.accelerator.eq_ignore_ascii_case("cpu") {
        "—".into()
    } else {
        format!("{}× {}", r.gpus, r.accelerator)
    }
}

fn family_cell(status: Option<&MachineStatus>) -> String {
    let gpu = status.and_then(|s| s.gpus.first());
    let parts: Vec<&str> = gpu
        .into_iter()
        .flat_map(|g| [g.family.as_deref(), g.memory_class.as_deref()])
        .flatten()
        .collect();
    if parts.is_empty() {
        "—".into()
    } else {
        parts.join(" · ")
    }
}

pub(crate) fn spent(r: &Rental) -> String {
    match (r.spend_usd_micros, r.spend_basis.as_deref()) {
        (Some(micros), Some("charged")) => usd(micros),
        (Some(micros), Some("unmetered")) => format!("{} unmetered", usd(micros)),
        (Some(micros), _) => format!("{} est.", usd(micros)),
        (None, _) => "—".into(),
    }
}

/// The rentals' accrued total, on its weakest basis; one whose Hub said nothing makes it a floor.
pub(crate) fn accrued(rentals: &LiveRentals) -> String {
    let Some(total) = rentals.accrued_usd_micros else {
        return String::new();
    };
    let suffix = match rentals.accrued_basis.as_deref() {
        Some("charged") => "",
        Some("unmetered") => " unmetered",
        _ => " est.",
    };
    let floor = if rentals.accrued_floor { "at least " } else { "" };
    format!(" · accrued {floor}{}{suffix}", usd(total))
}

fn uptime(m: &Machine) -> String {
    let since = m
        .rental
        .as_ref()
        .map(|r| r.rented_at_ms)
        .or(m.status.as_ref().map(|s| s.node.started_at_ms));
    since.map_or("—".into(), |at| clock(now_ms() - at))
}

/// When an idle machine ends itself: a rental with work names no deadline and ends after it.
pub(crate) fn ends_cell(m: &Machine) -> String {
    match (m.status.as_ref().map(|s| s.idle_deadline_ms), m.kind) {
        (Some(Some(at)), _) if at > now_ms() => format!("in {}{}", clock(at - now_ms()), holds(m)),
        (Some(Some(_)), _) => "now".into(),
        (Some(None), MachineKind::Rental) => "after its jobs".into(),
        _ => "—".into(),
    }
}

/// What keeps an idle machine up that is no job (cl-1193): a keepalive, an SSH session.
fn holds(m: &Machine) -> String {
    let Some(status) = &m.status else { return String::new() };
    let kept = status.kept_alive_ms.map(|_| " · kept alive");
    let ssh = (status.node.ssh_sessions > 0).then_some(" · ssh open");
    [kept, ssh].into_iter().flatten().collect()
}

/// Since when the Hub cannot reach a live rental its provider reports running.
fn unreachable_since(m: &Machine) -> Option<i64> {
    let since = m.rental.as_ref()?.unreachable_since_ms?;
    (m.state == MachineState::Ready).then_some(since)
}

/// A machine whose end failed: why, and that it was not ended.
fn end_failed(m: &Machine) -> Option<String> {
    let why = m.end_failed.as_deref()?;
    let billing = if m.kind == MachineKind::Rental { " and may still be billing" } else { "" };
    Some(format!("{} was not shut down{billing}: {why}. `cozy machine end {}` asks again.", m.called(), m.handle()))
}

/// A rental whose end is asked and that its Hub hasn't confirmed gone (cl-1889): it still bills.
pub(crate) fn unconfirmed(m: &Machine) -> Option<String> {
    if m.kind != MachineKind::Rental || m.state != MachineState::Ending {
        return None;
    }
    let why = m.end_unconfirmed.as_deref().map(|why| format!(" {why}")).unwrap_or_default();
    Some(format!("Shutting down {}. It bills until {} confirms that it's gone.{why}", m.called(), m.hub))
}

/// Why nothing runs on it, and what becomes of it (cl-977).
pub(crate) fn broken(m: &Machine) -> Option<String> {
    let broken = m.broken.as_ref().filter(|_| m.state != MachineState::Ended)?;
    let then = match m.kind {
        MachineKind::Rental if m.status.as_ref().is_some_and(|s| s.node.phase == api::calcifer::NodePhase::Releasing) => "it is releasing itself",
        _ if broken.code == "machine_changed" => return Some(format!("{} Use it as a new machine: `cozy machine accept {name}`. Or end the rental: `cozy machine end {name}`.", broken.message, name = m.name)),
        MachineKind::Rental if broken.code == "key_lost" => "nothing can be sent to it any more, and it costs money until you end it",
        MachineKind::Rental if broken.code == "silent_after_update" => "it takes no new work; its Hub releases it if it stays silent",
        MachineKind::Rental => "it releases itself once nothing runs there",
        _ => "it takes no work, stops after 2 idle minutes, and its next use starts it and checks again",
    };
    Some(format!("{} ({}); {then}", broken.message, broken.code))
}

/// What the owner of a rental its Hub is ending can do (its provider stopped it: cl-1203): it takes no runs and is destroyed.
fn closing(m: &Machine) -> Option<String> {
    let reason = m.reason.as_deref().filter(|_| m.state == MachineState::Ending)?;
    let r = m.rental.as_ref()?;
    Some(format!(
        "{} is ending ({reason}): it takes no runs, and its Hub destroys it. To keep working: `cozy machine rent {}`.",
        m.name, r.sku
    ))
}

/// Its kind, `dev` for a dev build, and the Hub it is from when that is not this one.
fn kind_cell(ctx: &Context, m: &Machine) -> String {
    let dev = match m.status.as_ref().is_some_and(|s| s.node.dev) {
        true => " dev",
        false => "",
    };
    match ctx.other_hub(&m.hub) {
        Some(hub) => format!("{}{dev} at {hub}", kind(m)),
        None => format!("{}{dev}", kind(m)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use api::calcifer::RcFollow;

    fn test_ctx() -> Context {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.keep();
        Context::new(
            false,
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

    fn listing() -> MachineList {
        let machine = serde_json::from_value(serde_json::json!({
            "name": "test-machine",
            "kind": "rental",
            "state": "ready",
            "hub": "https://tensorhub.com"
        }))
        .unwrap();
        MachineList {
            machines: vec![machine],
            hubs: vec![],
            unanswered: vec![],
            signed_out: vec![],
            rentals: LiveRentals::default(),
        }
    }

    #[test]
    fn machine_list_closed_pipe_stops_cleanly_but_other_write_errors_propagate() {
        let mut ctx = test_ctx();
        let list = listing();
        for (json, full) in [(false, false), (false, true), (true, false), (true, true)] {
            ctx.json = json;
            ctx.full = full;
            let (reader, mut writer) = io::pipe().unwrap();
            drop(reader);
            assert_eq!(print(&ctx, &list, &mut writer).unwrap(), ExitCode::SUCCESS);
            // A buffered writer sees the closed reader only on flush.
            let mut buffered = io::BufWriter::with_capacity(65536, writer);
            assert_eq!(print(&ctx, &list, &mut buffered).unwrap(), ExitCode::SUCCESS);
            let mut full_device = &mut [][..];
            assert_eq!(print(&ctx, &list, &mut full_device).unwrap_err().code, "stdout_write");
        }
    }

    /// Who asked for a rental's end reads that it still bills until the Hub confirms it, in the list and on the machine (cl-1889).
    #[test]
    fn an_ending_rental_says_that_it_still_bills() {
        let (ctx, mut list) = (test_ctx(), listing());
        let said = "Shutting down test-machine. It bills until https://tensorhub.com confirms that it's gone.";
        let printed = |list: &MachineList| {
            let mut bytes = Vec::new();
            print(&ctx, list, &mut bytes).unwrap();
            String::from_utf8(bytes).unwrap()
        };
        assert!(!printed(&list).contains(said));
        list.machines[0].state = MachineState::Ending;
        assert!(printed(&list).contains(said), "{}", printed(&list));
        assert_eq!(unconfirmed(&list.machines[0]).as_deref(), Some(said));
        list.machines[0].kind = MachineKind::Local;
        assert_eq!(unconfirmed(&list.machines[0]), None);
    }

    #[test]
    fn machine_list_preserves_projection_empty_hints_and_unanswered_status() {
        let mut ctx = test_ctx();
        let mut list = listing();
        for full in [false, true] {
            ctx.json = true;
            ctx.full = full;
            let mut bytes = Vec::new();
            assert_eq!(print(&ctx, &list, &mut bytes).unwrap(), ExitCode::SUCCESS);
            let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(value["machines"][0]["name"], "test-machine");
            assert_eq!(value.get("hubs").is_some(), full);
            assert_eq!(bytes.iter().filter(|&&b| b == b'\n').count(), 1);
        }
        list.machines.clear();
        list.unanswered.push(api::calcifer::HubProblem {
            hub: "example".into(),
            code: "offline".into(),
            message: "not reachable".into(),
        });
        for json in [false, true] {
            ctx.json = json;
            let mut bytes = Vec::new();
            assert_eq!(print(&ctx, &list, &mut bytes).unwrap(), ExitCode::FAILURE);
            let (reader, mut writer) = io::pipe().unwrap();
            drop(reader);
            assert_eq!(print(&ctx, &list, &mut writer).unwrap(), ExitCode::FAILURE);
            if !json {
                let message = String::from_utf8(bytes).unwrap();
                assert!(message.contains("machines: none"));
                assert!(message.contains("cozy machine rent"));
            }
        }
    }

    #[test]
    fn strassen_machine_show_displays_executor_preserves_rc_and_omits_zero_python_disk_buckets() {
        let ctx = test_ctx();
        let status = MachineStatus {
            node: api::calcifer::NodeStatus {
                version: "0.29.0".into(),
                platform: "linux-x86_64".into(),
                phase: api::calcifer::NodePhase::Ready,
                commit: "abc1234".into(),
                executor_backend: "strassen".into(),
                ..Default::default()
            },
            disk_total_bytes: 100 << 30,
            disk_free_bytes: 80 << 30,
            disk_models_bytes: 10 << 30,
            disk_environments_bytes: 0,
            disk_runtime_bytes: 0,
            disk_runs_bytes: 0,
            ..Default::default()
        };
        let fields = status_fields(&status);
        assert!(
            fields.iter().any(|(k, v)| k == "executor" && v == "strassen"),
            "expected executor field in {fields:?}"
        );
        let disk_use = fields
            .iter()
            .find(|(k, _)| k == "disk use")
            .map(|(_, v)| v.as_str())
            .expect("disk use present");
        assert!(disk_use.contains("models"));
        assert!(!disk_use.contains("package environments"), "zero-byte Python bucket leaked: {disk_use}");
        assert!(!disk_use.contains("Runtime"), "zero-byte Python bucket leaked: {disk_use}");

        let m = Machine {
            name: "pod-strassen".into(),
            kind: MachineKind::Rental,
            state: MachineState::Ready,
            status: Some(status),
            rc: Some(RcFollow {
                rc: "rc/0.29.0".into(),
                state: "current".into(),
                detail: "matches open RC".into(),
            }),
            ..serde_json::from_value(serde_json::json!({
                "name": "pod-strassen",
                "kind": "rental",
                "state": "ready",
                "hub": "https://tensorhub.com"
            }))
            .unwrap()
        };
        let rendered = record(&ctx, &m, None).lines().join("\n");
        assert!(rendered.contains("executor"), "rendered missing executor:\n{rendered}");
        assert!(rendered.contains("strassen"), "rendered missing strassen:\n{rendered}");
        assert!(rendered.contains("rc/0.29.0 current: matches open RC"), "rc line dropped on Strassen pod:\n{rendered}");
    }

    #[test]
    fn machine_show_renders_opportunistically_warm_resident_executors() {
        let ctx = test_ctx();
        let status = MachineStatus {
            node: api::calcifer::NodeStatus {
                resident: vec![api::machine::Resident {
                    checkpoints: vec!["sha256:abcdef0123456789abcdef0123456789".into()],
                    gpus: vec![0],
                    level: "gpu".into(),
                }],
                ..Default::default()
            },
            locked_projects: 2,
            ..Default::default()
        };
        let m = Machine {
            name: "pod-warm".into(),
            kind: MachineKind::Rental,
            state: MachineState::Ready,
            status: Some(status),
            ..serde_json::from_value(serde_json::json!({
                "name": "pod-warm",
                "kind": "rental",
                "state": "ready",
                "hub": "https://tensorhub.com"
            }))
            .unwrap()
        };
        let rendered = record(&ctx, &m, None).lines().join("\n");
        assert!(
            rendered.contains("resident gpu 0") && rendered.contains("abcdef012345 (gpu)"),
            "expected resident GPU entry in rendered machine show:\n{rendered}"
        );
        assert!(rendered.contains("2 locked"), "{rendered}");
    }

    #[test]
    fn machine_list_shows_legacy_ed25519_upgrade_hint_when_signed_out() {
        use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};

        let dir = tempfile::tempdir().unwrap();
        let home = platform::paths::Home::under(dir.path());
        std::fs::create_dir_all(home.keys()).unwrap();
        let hub = api::config::Origin::parse("https://tensorhub.com").unwrap();
        let legacy_v1 = serde_json::to_vec(&serde_json::json!({
            "version": 1,
            "hub": hub.as_str(),
            "email": "alice@example.com",
            "device_key_id": "dk_legacy",
            "private_key": URL_SAFE_NO_PAD.encode([0x42u8; 32]),
        }))
        .unwrap();
        std::fs::write(hub.device_key(&home), legacy_v1).unwrap();

        let ctx = Context::new(
            false,
            false,
            false,
            api::config::Loaded {
                config: Default::default(),
                home,
                user_home: dir.path().into(),
                warnings: vec![],
            },
            output::Term::detect(),
        );
        let mut list = listing();
        list.signed_out.push(hub.to_string());
        let mut bytes = Vec::new();
        assert_eq!(print(&ctx, &list, &mut bytes).unwrap(), ExitCode::SUCCESS);
        let text = String::from_utf8(bytes).unwrap();
        assert!(
            text.contains(api::hub::LEGACY_KEY_HINT),
            "expected legacy upgrade hint in machine ls output:\n{text}"
        );
    }
}
