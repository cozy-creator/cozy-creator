//! `cozy run watch`: one run: what it ran, how it ended, its outputs and its result. With `--full`, all
//! its machine measured of it and of each call it made: where its execution time went (executor start, construction, each stage and its steps,
//! and what no measurement covers), the models it ran as resolved (release and lane), each
//! component's attention and GEMM kernels, every GPU's attention kernels (the one that served,
//! the others and why not), each GPU's memory (bytes moved by source, per step, and what make
//! room took), its calls, and its log.
use std::{
    io::{self, Write},
    process::ExitCode,
};

use api::{
    calcifer::{Event, Run, Status},
    error::Error,
    calcifer::report::{self, Measured},
};

use super::follow;
use crate::{Context, output};

/// A run not yet settled is followed to its end in every mode (Ctrl-C stops following, never the
/// run): with `--json`, Calcifer's events as NDJSON, then the run's record as the last line.
/// `once`: a snapshot instead. The exit code is the run's: 1 when it failed or was canceled.
pub(crate) async fn exec(
    ctx: &Context,
    id: &str,
    once: bool,
    download: Option<&std::path::Path>,
    previews: Option<&std::path::Path>,
) -> Result<ExitCode, Error> {
    let calcifer = ctx.calcifer().await?;
    let address = crate::calcifer_client::RunAddress::current(ctx, id).await?;
    // `--full`: what it measured, its calls and what it was asked; a person's view and `--json` hold the rest.
    let detail: &[(&str, &str)] = if ctx.full { &[("detail", "full")] } else { &[] };
    let mut run: Run = calcifer.get_query(&address.path(), detail).await?;
    if !once && !follow::settled(&run) {
        let ended = super::previewed(ctx, run, previews).await?;
        if let Some(dir) = download {
            super::downloaded(ctx, &ended, dir).await?;
        }
        if !ctx.json {
            return Ok(follow::exit_code(&ended));
        }
        run = calcifer.get_query(&crate::calcifer_client::RunAddress::of(&ended).path(), detail).await?;
        if let Err(error) = output::try_ndjson(&run_record_event(&run)) {
            return Ok(output::refuse(false, &error));
        }
        return Ok(follow::exit_code(&run));
    }
    if let Some(dir) = download {
        super::downloaded(ctx, &run, dir).await?;
    }
    let mut log_lines = Vec::new();
    if ctx.full && !ctx.json && follow::settled(&run) {
        // A settled run's stream replays its log and closes.
        let mut events = calcifer.events(&crate::calcifer_client::RunAddress::of(&run), 0);
        // Each stage the run entered, at its time since the run was accepted: what a run whose
        // machine was lost has to say about where it got to.
        let start = run.accepted_at_ms.unwrap_or(run.created_at_ms);
        while let Some(event) = events.next().await {
            match event? {
                Event::Log { level, text, at_ms, .. } if level == "stage" => {
                    log_lines.push(format!("  stage: {text} (at {})", duration((at_ms - start).max(0) as f64)));
                }
                Event::Log { level, text, .. } => log_lines.push(format!("  {level}: {text}")),
                _ => {}
            }
        }
    }
    let result = write_snapshot(ctx, &run, &log_lines, &mut anstream::stdout().lock());
    match result {
        // The usual JSON refusal uses stdout, which has just failed.
        Err(error) if ctx.json && error.code == "stdout_write" => Ok(output::refuse(false, &error)),
        other => other,
    }
}

fn write_snapshot(
    ctx: &Context,
    run: &Run,
    log_lines: &[String],
    out: &mut impl Write,
) -> Result<ExitCode, Error> {
    let written = write_snapshot_body(ctx, run, log_lines, out);
    output::stdout_result(written.and_then(|()| out.flush()))
        .map_err(|error| Error::internal("stdout_write", format!("Could not write the run summary: {error}")))?;
    Ok(snapshot_exit_code(run))
}

fn write_snapshot_body(
    ctx: &Context,
    run: &Run,
    log_lines: &[String],
    out: &mut impl Write,
) -> io::Result<()> {
    if ctx.json {
        return writeln!(out, "{}", output::format_json(run));
    }
    if !ctx.full && matches!(run.status, Status::Failed | Status::Canceled) {
        return follow::write_record(ctx, run, None, out);
    }
    let measured = run.report.as_ref().map_or(&[][..], |report| &report.measured);
    let mut fields = follow::fields(ctx, run);
    if let Some(report) = run.report.as_ref().filter(|r| !r.attention_pins.is_empty()) {
        fields = fields.field("attention kernel", report.attention_pins.join(", "));
    }
    if let Some(weights) = weights(run) {
        fields = fields.field("weights", weights);
    }
    fields.write(out)?;
    if !ctx.full {
        if !follow::settled(run) {
            follow::write_next(ctx, run, out)?;
        }
        return writeln!(out, "its stages, memory, calls and log: cozy run show {} --full", super::handle(run));
    }
    grid(&["STAGE", "TIME", "DETAIL"], measured, stage_rows).write(ctx, "stages", out)?;
    grid(&["SLOT", "MODEL", "LANE"], measured, model_rows).write(ctx, "models", out)?;
    grid(&["COMPONENT", "ATTENTION", "GEMM"], measured, component_rows).write(ctx, "components", out)?;
    let gpus = grid(&["GPU", "ARCH", "KERNEL", "STATE", "COMPILE", "DETAIL"], measured, gpu_rows);
    gpus.write(ctx, "attention kernels", out)?;
    let memory = grid(
        &["GPU", "SCOPE", "KEPT", "LEASED", "STORE", "DERIVED", "STALL", "PEAK", "COMPUTE", "EVICTED", "LEFTOVER"],
        measured,
        memory_rows,
    );
    memory.write(ctx, "memory", out)?;
    let steps = grid(&["GPU", "STEP", "CAPACITY", "HIT", "KEPT", "STORE", "DERIVED", "PREFETCHED", "EVICTED"], measured, step_rows);
    steps.write(ctx, "memory by step", out)?;
    grid(&["GPU", "STEP", "FOR", "NEED", "FREED", "WAITED"], measured, make_room_rows).write(ctx, "make room", out)?;
    if !run.calls.is_empty() {
        writeln!(out, "\ncalls")?;
        let mut table =
            output::Table::new(ctx, ["#", "FUNCTION", "LABEL", "STATUS", "TIME", "REASON"]);
        for call in &run.calls {
            let ms = (call.finished_at_ms - call.called_at_ms).max(0) as f64;
            let status = match (call.memoized, follow::keyed(&call.memo_basis)) {
                (true, keyed) => format!("{} (memoized{keyed})", call.status),
                (false, "") => call.status.clone(),
                (false, keyed) => format!("{} (computed{keyed})", call.status),
            };
            let reason = call
                .reason
                .as_ref()
                .filter(|r| run.reason.as_ref().is_none_or(|own| own.message != r.message))
                .map(|r| r.message.clone())
                .unwrap_or_default();
            table = table.row([
                call.path(),
                call.function.clone(),
                call.label.clone(),
                status,
                duration(ms),
                reason,
            ]);
        }
        for line in table.lines() {
            writeln!(out, "{line}")?;
        }
    }
    if !log_lines.is_empty() {
        writeln!(out, "\nlog")?;
        for line in log_lines {
            writeln!(out, "{line}")?;
        }
    }
    if !follow::settled(run) {
        follow::write_next(ctx, run, out)?;
    }
    Ok(())
}

/// Exit code for a `--once` or already-settled snapshot (no follow was interrupted).
fn snapshot_exit_code(run: &Run) -> ExitCode {
    match run.status {
        Status::Failed | Status::Canceled => ExitCode::FAILURE,
        _ => ExitCode::SUCCESS,
    }
}

/// What the run's machine had of the weights it loads and what it waited for, as its measurements say (`weights`, cl-1102): only
/// what wasn't there comes before it starts, once, whichever run's download brings it; extras come in the background, and it
/// never waits for them.
fn weights(run: &Run) -> Option<String> {
    let weights = run.measurements.as_ref()?.get("weights")?;
    let bytes = |key: &str| weights.get(key).and_then(serde_json::Value::as_u64).unwrap_or(0);
    let (has, needs, extras) = (bytes("has"), bytes("needs"), bytes("extras"));
    let mut words = match (needs, has) {
        (0, 0) => return None,
        (0, has) => format!("all {} already on this machine", output::bytes(has)),
        (needs, 0) => format!("waited for {} to download", output::bytes(needs)),
        (needs, has) => format!("waited for {} to download; {} already on this machine", output::bytes(needs), output::bytes(has)),
    };
    if extras > 0 {
        words += &format!("; {} more in the background, not waited for", output::bytes(extras));
    }
    Some(words)
}

/// A table's rows before they meet the terminal. With more than one measured, each row leads
/// with who measured it.
struct Grid {
    header: Vec<&'static str>,
    rows: Vec<Vec<String>>,
}

fn grid(
    header: &[&'static str],
    measured: &[Measured],
    rows_of: fn(&Measured) -> Vec<Vec<String>>,
) -> Grid {
    let lead = measured.len() > 1;
    let header = lead
        .then_some("CALL")
        .into_iter()
        .chain(header.iter().copied());
    let rows = measured.iter().flat_map(|m| {
        rows_of(m).into_iter().map(move |row| {
            let who = lead.then(|| m.by.clone());
            who.into_iter().chain(row).collect::<Vec<_>>()
        })
    });
    Grid {
        header: header.collect(),
        rows: rows.collect(),
    }
}

impl Grid {
    fn write(self, ctx: &Context, title: &str, out: &mut impl Write) -> io::Result<()> {
        if self.rows.is_empty() {
            return Ok(());
        }
        writeln!(out, "\n{title}")?;
        let table = output::Table::new(ctx, self.header);
        for line in self.rows.into_iter().fold(table, output::Table::row).lines() {
            writeln!(out, "{line}")?;
        }
        Ok(())
    }
}

/// Where the span's time went, in the order it ran, and last what no measurement covers.
fn stage_rows(measured: &Measured) -> Vec<Vec<String>> {
    let row = |stage: &report::Stage| {
        let detail = match (&stage.steps, stage.legs.is_empty(), stage.unaccounted) {
            (_, _, true) => "no measurement covers it".to_owned(),
            (Some(steps), ..) => format!("{} × {}", steps.count, duration(steps.each_ms)),
            (None, false, _) => {
                let legs: Vec<String> = stage.legs.iter().map(|leg| format!("{} {}", leg.name, duration(leg.ms))).collect();
                legs.join(", ")
            }
            (None, true, _) => String::new(),
        };
        vec![stage.name.clone(), duration(stage.ms), detail]
    };
    measured.stages.iter().map(row).collect()
}

/// Each model slot's checkpoint: its repository and release, or its hash when it was passed
/// by value, and the lane it was resolved in with its header's precision family.
fn model_rows(measured: &Measured) -> Vec<Vec<String>> {
    let row = |m: &report::Model| {
        let mut model = match (m.model.is_empty(), m.release.is_empty()) {
            (true, _) => m.manifest.chars().take(19).collect(),
            (false, true) => m.model.clone(),
            (false, false) => format!("{}@{}", m.model, m.release),
        };
        for a in &m.adapters {
            model += &format!(" + {},{} on {}", a.model, a.strength, a.components.join(", "));
        }
        let lane = match m.precision.is_empty() {
            true => or_dash(&m.lane),
            false => format!("{} ({})", or_dash(&m.lane), m.precision),
        };
        vec![m.slot.clone(), model, lane]
    };
    measured.models.iter().map(row).collect()
}

/// Each component's attention and GEMM kernels (a 16-bit lane's components have no GEMM row),
/// a GEMM that served below its lane with what it wanted and why.
fn component_rows(measured: &Measured) -> Vec<Vec<String>> {
    let gemm = |g: &report::Gemm| match &g.fallback {
        None => format!("{} ({})", g.kernel, g.format),
        Some(f) => {
            let served = if f.served.is_empty() { String::new() } else { format!("{}; ", f.served) };
            format!("{} ({served}wanted {}: {})", g.kernel, f.wanted, f.reason)
        }
    };
    let row = |c: &report::Component| {
        let gemms: Vec<String> = c.gemm.iter().map(gemm).collect();
        vec![c.component.clone(), or_dash(&c.attention.join("; ")), or_dash(&gemms.join("; "))]
    };
    measured.components.iter().map(row).collect()
}

/// Every GPU's attention kernels (the one that served, and the others with why not) and where each package
/// Triton set came from.
fn gpu_rows(measured: &Measured) -> Vec<Vec<String>> {
    let row = |k: &report::Kernel| {
        let state = match (k.served, k.progress) {
            (true, _) => "served".to_owned(),
            (false, Some(p)) => format!("{} ({}%)", k.state, output::percent(p)),
            (false, None) => k.state.clone(),
        };
        let compile = if k.compile_ms > 0.0 { duration(k.compile_ms) } else { "-".into() };
        let gpu = k.gpu.map_or("?".into(), |n| n.to_string());
        vec![gpu, k.arch.clone(), k.kernel.clone(), state, compile, or_dash(&k.detail)]
    };
    measured.kernels.iter().map(row).collect()
}

/// Each GPU's whole request: the bytes moved by source at their rate against the measured
/// ceiling, the stall, the most it held, the compute bytes, what make_room took and what it still
/// held at the end.
fn memory_rows(measured: &Measured) -> Vec<Vec<String>> {
    let bytes = |n: Option<u64>| n.map_or_else(|| "-".into(), output::bytes);
    let row = |m: &report::Memory| {
        vec![
            m.gpu.to_string(),
            m.scope.clone(),
            moved(&m.kept),
            moved(&m.leased),
            moved(&m.store),
            moved(&m.derived),
            duration(m.stall_ms),
            bytes(m.peak),
            bytes(m.compute),
            taken(&m.evicted),
            bytes(m.leftover),
        ]
    };
    measured.memory.iter().map(row).collect()
}

/// Bytes and, when they took time, their rate and its share of the ceiling: `3.2 GiB @ 11.4 GB/s (48%)`.
fn moved(moved: &report::Moved) -> String {
    if moved.bytes == 0 {
        return "-".into();
    }
    let mut text = output::bytes(moved.bytes);
    if let Some(gbps) = moved.gbps {
        text.push_str(&format!(" @ {gbps:.1} GB/s"));
        if let Some(share) = moved.ceiling_share {
            text.push_str(&format!(" ({:.0}%)", 100.0 * share));
        }
    }
    text
}

/// What make_room took, by class: `F 1.2 GiB, S 300 MiB`.
fn taken(taken: &[report::Taken]) -> String {
    let said: Vec<String> = taken.iter().map(|t| format!("{} {}", t.class, output::bytes(t.bytes))).collect();
    or_dash(&said.join(", "))
}

/// Each GPU's steps: the free bytes at its start, the bytes its binds found mapped (hit), adopted
/// (kept), read (store) and refilled from a derived entry, how many were prefetched, and what
/// make_room took in it.
fn step_rows(measured: &Measured) -> Vec<Vec<String>> {
    let bytes = |n: u64| if n == 0 { "-".to_string() } else { output::bytes(n) };
    let row = |s: &report::Step| {
        vec![
            s.gpu.to_string(),
            s.step.to_string(),
            s.capacity.map_or("-".into(), output::bytes),
            bytes(s.hit),
            bytes(s.kept),
            bytes(s.store),
            bytes(s.derived),
            bytes(s.prefetched),
            s.evicted.as_deref().map_or("-".into(), taken),
        ]
    };
    measured.steps.iter().map(row).collect()
}

/// Each make_room that had to take bytes: its step, what asked, the bytes asked and taken, and the
/// release events it waited on.
fn make_room_rows(measured: &Measured) -> Vec<Vec<String>> {
    let row = |m: &report::MakeRoom| {
        let (need, freed) = (output::bytes(m.need), output::bytes(m.freed));
        vec![m.gpu.to_string(), m.step.to_string(), m.trigger.clone(), need, freed, m.waited.to_string()]
    };
    measured.make_room.iter().map(row).collect()
}

fn or_dash(text: &str) -> String {
    match text.is_empty() {
        true => "-".into(),
        false => text.into(),
    }
}

/// Typed NDJSON envelope for the final run record emitted by `cozy run watch --json`.
fn run_record_event(run: &Run) -> output::TypedEvent<serde_json::Value> {
    output::TypedEvent {
        kind: "run.record",
        payload: serde_json::json!({
            "run": run,
        }),
    }
}

fn duration(ms: f64) -> String {
    crate::util::duration_ms(ms)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_record_ndjson_carries_type_discriminator_and_is_single_line() {
        let run: Run = serde_json::from_value(serde_json::json!({
            "id": "run-42",
            "number": 42,
            "name": "CO-42",
            "kind": "call",
            "target": "sdxl/generate",
            "hub": "https://tensorhub.com",
            "machine": "local",
            "status": "completed",
            "created_at_ms": 0
        }))
        .unwrap();
        let line = output::format_ndjson(&run_record_event(&run));
        assert!(!line.contains('\n'));
        let parsed: serde_json::Value = serde_json::from_str(&line).unwrap();
        assert_eq!(parsed["type"], "run.record");
        assert_eq!(parsed["run"]["name"], "CO-42");
    }

    fn test_ctx(json: bool, full: bool) -> Context {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.keep();
        Context::new(
            json,
            full,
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

    fn sample_run(status: &str) -> Run {
        serde_json::from_value(serde_json::json!({
            "id": "run-42",
            "number": 42,
            "name": "CO-42",
            "kind": "call",
            "target": "sdxl/generate",
            "hub": "https://tensorhub.com",
            "machine": "local",
            "status": status,
            "created_at_ms": 0,
            "report": {
                "attention_pins": ["flash"],
                "measured": [{
                    "by": "run",
                    "stages": [{"name": "denoise", "ms": 1200.0}]
                }]
            },
            "calls": [{
                "run": "run-42/0",
                "index": 0,
                "function": "sdxl/encode",
                "label": "prompt",
                "status": "succeeded",
                "called_at_ms": 100,
                "finished_at_ms": 250
            }]
        }))
        .unwrap()
    }

    #[test]
    fn run_summary_closed_pipe_stops_cleanly_and_preserves_exit_code() {
        let completed = sample_run("completed");
        let failed = sample_run("failed");
        let log_lines = vec!["  info: finished".to_owned()];

        for (json, full) in [(false, false), (false, true), (true, false), (true, true)] {
            let ctx = test_ctx(json, full);

            let (reader, mut writer) = io::pipe().unwrap();
            drop(reader);
            assert_eq!(write_snapshot(&ctx, &completed, &log_lines, &mut writer).unwrap(), ExitCode::SUCCESS);

            let mut buffered = io::BufWriter::with_capacity(65536, writer);
            assert_eq!(write_snapshot(&ctx, &completed, &log_lines, &mut buffered).unwrap(), ExitCode::SUCCESS);

            let mut full_device = &mut [][..];
            assert_eq!(write_snapshot(&ctx, &completed, &log_lines, &mut full_device).unwrap_err().code, "stdout_write");

            let (reader, mut writer) = io::pipe().unwrap();
            drop(reader);
            assert_eq!(write_snapshot(&ctx, &failed, &log_lines, &mut writer).unwrap(), ExitCode::FAILURE);
        }

        // Control: ordinary writes emit compact summary and --full tables, calls, and log.
        let mut short_bytes = Vec::new();
        assert_eq!(
            write_snapshot(&test_ctx(false, false), &completed, &log_lines, &mut short_bytes).unwrap(),
            ExitCode::SUCCESS
        );
        let short_text = String::from_utf8(short_bytes).unwrap();
        assert!(short_text.contains("CO-42"));
        assert!(short_text.contains("cozy run show CO-42 --full"));

        // One cut partway shows the words it kept; its reason goes to stderr, after.
        let (cut, mut shown) = (Run { result: Some(serde_json::json!({ "text": "The fox is" })), ..failed }, Vec::new());
        write_snapshot(&test_ctx(false, false), &cut, &log_lines, &mut shown).unwrap();
        assert!(String::from_utf8(shown).unwrap().contains("The fox is"));

        let mut full_bytes = Vec::new();
        assert_eq!(
            write_snapshot(&test_ctx(false, true), &completed, &log_lines, &mut full_bytes).unwrap(),
            ExitCode::SUCCESS
        );
        let full_text = String::from_utf8(full_bytes).unwrap();
        assert!(full_text.contains("stages"));
        assert!(full_text.contains("calls"));
        assert!(full_text.contains("log"));
        assert!(full_text.contains("info: finished"));
    }
}

