//! `cozy workflow`: launch, watch, list, and cancel detached sandboxed `.wasm` workflows
//! (`WORKFLOWS_V1`, `#4590`).
//!
//! Owner decision (2026-12-15): strictly accepts compiled `.wasm` Component Model binaries
//! (`\0asm` magic). Raw `.py`/`.sh` host execution on Engine is never accepted.
use std::{
    collections::BTreeMap,
    fs::{self, OpenOptions},
    io::Read as _,
    path::{Path, PathBuf},
    process::ExitCode,
};

use api::{
    calcifer::{
        MAX_WORKFLOW_WASM_BYTES, WorkflowEvent, WorkflowEventKind, WorkflowList, WorkflowRequest,
        WorkflowState, WorkflowStatus, validate_wasm_workflow_bytes,
    },
    error::{Error, Kind, exit_code},
};
use base64::Engine as _;
use clap::Subcommand;

use crate::{Context, calcifer_client, output};

#[derive(clap::Args, Debug)]
pub(crate) struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Launch a compiled sandboxed `.wasm` workflow on a machine.
    Run {
        /// Path to the compiled `.wasm` workflow component (`cozy:workflow/runtime@0.1.0`).
        #[arg(value_name = "FILE.WASM")]
        file: PathBuf,
        /// Named input asset reference or path (`KEY=PATH`), repeatable.
        #[arg(long = "input", value_name = "KEY=PATH")]
        inputs: Vec<String>,
        /// Named workflow parameter (`KEY=VALUE`, parsed as JSON when valid), repeatable.
        #[arg(long = "param", value_name = "KEY=VALUE")]
        params: Vec<String>,
        /// Machine to execute the workflow on (default: `local`).
        #[arg(long, value_name = "MACHINE")]
        on: Option<String>,
        /// Return immediately after launch without streaming live events.
        #[arg(long)]
        detach: bool,
        /// Wall-clock timeout in seconds.
        #[arg(long, value_name = "SECONDS")]
        timeout: Option<u64>,
        /// Optional human-readable workflow name (defaults to filename).
        #[arg(long, value_name = "NAME")]
        name: Option<String>,
    },
    /// Stream live RAM-only logs, steps, and outputs for a detached `.wasm` workflow.
    Watch {
        /// Workflow ID (for example `wf-...`).
        id: String,
        /// Machine hosting the workflow (optional when Calcifer already tracks the ID).
        #[arg(long, value_name = "MACHINE")]
        on: Option<String>,
    },
    /// List active and recent detached `.wasm` workflows.
    #[command(alias = "list")]
    Ls {
        /// Filter to a single machine.
        #[arg(long, value_name = "MACHINE")]
        on: Option<String>,
    },
    /// Cancel a running detached `.wasm` workflow and its active child runs.
    Cancel {
        /// Workflow ID to cancel.
        id: String,
        /// Machine hosting the workflow (optional when Calcifer already tracks the ID).
        #[arg(long, value_name = "MACHINE")]
        on: Option<String>,
    },
}

pub(crate) async fn exec(ctx: &Context, args: Args) -> Result<ExitCode, Error> {
    match args.command {
        Command::Run {
            file,
            inputs,
            params,
            on,
            detach,
            timeout,
            name,
        } => run(ctx, &file, &inputs, &params, on, detach, timeout, name).await,
        Command::Watch { id, on } => watch(ctx, &id, on.as_deref()).await,
        Command::Ls { on } => list(ctx, on.as_deref()).await,
        Command::Cancel { id, on } => cancel(ctx, &id, on.as_deref()).await,
    }
}

fn read_wasm_file_validated(path: &Path) -> Result<(Vec<u8>, String), Error> {
    let meta = fs::symlink_metadata(path).map_err(|e| {
        Error::new(
            Kind::Validation,
            "workflow_file_unreadable",
            format!("Cannot read {}: {e}", path.display()),
        )
    })?;
    if !meta.file_type().is_file() {
        return Err(Error::new(
            Kind::Validation,
            "wasm_module_invalid",
            format!(
                "{} is not a regular file; provide a compiled .wasm workflow binary",
                path.display()
            ),
        ));
    }
    let mut file = OpenOptions::new().read(true).open(path).map_err(|e| {
        Error::new(
            Kind::Validation,
            "workflow_file_unreadable",
            format!("Cannot open {}: {e}", path.display()),
        )
    })?;
    let mut bytes = Vec::with_capacity((meta.len() as usize).min(MAX_WORKFLOW_WASM_BYTES));
    file.by_ref()
        .take((MAX_WORKFLOW_WASM_BYTES as u64) + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| {
            Error::new(
                Kind::Validation,
                "workflow_file_unreadable",
                format!("Cannot read {}: {e}", path.display()),
            )
        })?;
    let sha256 = validate_wasm_workflow_bytes(&bytes, None)
        .map_err(|(code, msg)| Error::new(Kind::Validation, code, msg))?;
    Ok((bytes, sha256))
}

fn parse_kv(raw: &str, flag: &str) -> Result<(String, String), Error> {
    let Some((k, v)) = raw.split_once('=') else {
        return Err(Error::new(
            Kind::Usage,
            "invalid_flag_value",
            format!("{flag} expects KEY=VALUE, got {raw:?}"),
        ));
    };
    let key = k.trim();
    if key.is_empty() {
        return Err(Error::new(
            Kind::Usage,
            "invalid_flag_value",
            format!("{flag} key must not be empty in {raw:?}"),
        ));
    }
    Ok((key.to_owned(), v.to_owned()))
}

fn parse_params(raw_params: &[String]) -> Result<BTreeMap<String, serde_json::Value>, Error> {
    let mut map = BTreeMap::new();
    for entry in raw_params {
        let (k, v) = parse_kv(entry, "--param")?;
        let val =
            serde_json::from_str::<serde_json::Value>(&v).unwrap_or(serde_json::Value::String(v));
        map.insert(k, val);
    }
    Ok(map)
}

fn parse_inputs(raw_inputs: &[String]) -> Result<BTreeMap<String, String>, Error> {
    let mut map = BTreeMap::new();
    for entry in raw_inputs {
        let (k, v) = parse_kv(entry, "--input")?;
        map.insert(k, v);
    }
    Ok(map)
}

#[allow(clippy::too_many_arguments)]
async fn run(
    ctx: &Context,
    file: &Path,
    raw_inputs: &[String],
    raw_params: &[String],
    on: Option<String>,
    detach: bool,
    timeout: Option<u64>,
    name: Option<String>,
) -> Result<ExitCode, Error> {
    let (bytes, sha256) = read_wasm_file_validated(file)?;
    let params = parse_params(raw_params)?;
    let inputs = parse_inputs(raw_inputs)?;
    let label = name.unwrap_or_else(|| {
        file.file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("workflow.wasm")
            .to_owned()
    });
    let req = WorkflowRequest {
        id: String::new(),
        name: label,
        wasm_base64: base64::engine::general_purpose::STANDARD.encode(&bytes),
        wasm_sha256: Some(sha256),
        params,
        inputs,
        timeout_s: timeout,
        machine: on.clone(),
    };
    let client = ctx.calcifer().await?;
    let state: WorkflowState = client.post("/v1/workflows", &req, None).await?;
    if detach {
        if ctx.json {
            output::json(&state);
        } else {
            let on_label = state.machine.as_deref().unwrap_or("local");
            anstream::println!("{} ({}) on {}", state.id, state.status, on_label);
            output::next(ctx, &[&format!("cozy workflow watch {}", state.id)]);
        }
        return Ok(ExitCode::SUCCESS);
    }
    watch_stream(
        ctx,
        &client,
        &state.id,
        state.machine.as_deref().or(on.as_deref()),
    )
    .await
}

async fn watch(ctx: &Context, id: &str, on: Option<&str>) -> Result<ExitCode, Error> {
    let client = ctx.calcifer().await?;
    watch_stream(ctx, &client, id, on).await
}

async fn watch_stream(
    ctx: &Context,
    client: &calcifer_client::Client,
    id: &str,
    on: Option<&str>,
) -> Result<ExitCode, Error> {
    let base_path = calcifer_client::path(&["v1", "workflows", id]);
    let stream_path = match on.map(str::trim).filter(|s| !s.is_empty()) {
        Some(machine) => format!(
            "{base_path}?machine={}",
            url::form_urlencoded::byte_serialize(machine.as_bytes()).collect::<String>()
        ),
        None => base_path,
    };
    let mut stream = client.watch::<WorkflowEvent>(&stream_path).await?;
    let mut final_status = None;
    while let Some(ev) = stream.next().await {
        if ctx.json {
            if output::try_ndjson(&ev)? == output::StdoutState::Closed {
                return Ok(ExitCode::SUCCESS);
            }
        } else {
            render_event(&ev);
        }
        if let WorkflowEventKind::Done { state } = ev.kind {
            final_status = Some(state.status);
            break;
        }
    }
    match final_status {
        Some(WorkflowStatus::Succeeded) => Ok(ExitCode::SUCCESS),
        Some(_) => Ok(ExitCode::from(exit_code::INTERNAL as u8)),
        None => Err(Error::new(
            Kind::Unavailable,
            "workflow_stream_closed",
            format!("workflow {id} stream closed before reporting a final status"),
        )
        .next(format!("cozy workflow watch {id}"))),
    }
}

fn render_event(ev: &WorkflowEvent) {
    match &ev.kind {
        WorkflowEventKind::Status { state } => {
            anstream::println!(
                "workflow {} [{}] sha256:{}",
                state.id,
                state.status,
                &state.wasm_sha256[..state.wasm_sha256.len().min(12)]
            );
        }
        WorkflowEventKind::Log { level, message } => {
            anstream::println!("[{level}] {message}");
        }
        WorkflowEventKind::Step {
            target,
            run_id,
            status,
        } => {
            anstream::println!("step {target} ({run_id}): {status}");
        }
        WorkflowEventKind::Output { name, artifact_ref } => {
            anstream::println!("output {name} = {artifact_ref}");
        }
        WorkflowEventKind::Done { state } => {
            if let Some(err) = &state.error_message {
                anstream::eprintln!(
                    "workflow {} {}: {} ({})",
                    state.id,
                    state.status,
                    err,
                    state.error_code.as_deref().unwrap_or("error")
                );
            } else {
                anstream::println!("workflow {} {}", state.id, state.status);
            }
        }
    }
}

async fn list(ctx: &Context, on: Option<&str>) -> Result<ExitCode, Error> {
    let client = ctx.calcifer().await?;
    let list: WorkflowList = match on.map(str::trim).filter(|s| !s.is_empty()) {
        Some(machine) => {
            client
                .get_query("/v1/workflows", &[("machine", machine)])
                .await?
        }
        None => client.get("/v1/workflows").await?,
    };
    if ctx.json {
        output::json(&list);
        return Ok(ExitCode::SUCCESS);
    }
    if list.workflows.is_empty() {
        output::nothing(ctx, "No active or recent workflows.");
        return Ok(ExitCode::SUCCESS);
    }
    for wf in &list.workflows {
        let machine = wf.machine.as_deref().unwrap_or("local");
        let name = if wf.name.is_empty() {
            "-"
        } else {
            wf.name.as_str()
        };
        anstream::println!(
            "{}  {}  {}  {}  outputs={}",
            wf.id,
            wf.status,
            machine,
            name,
            wf.outputs.len()
        );
    }
    Ok(ExitCode::SUCCESS)
}

async fn cancel(ctx: &Context, id: &str, on: Option<&str>) -> Result<ExitCode, Error> {
    let client = ctx.calcifer().await?;
    let path = calcifer_client::path(&["v1", "workflows", id]);
    let state: WorkflowState = match on.map(str::trim).filter(|s| !s.is_empty()) {
        Some(machine) => client.delete_query(&path, &[("machine", machine)]).await?,
        None => client.delete(&path).await?,
    };
    if ctx.json {
        output::json(&state);
    } else {
        anstream::println!("{} {}", state.id, state.status);
    }
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Cli;
    use clap::Parser as _;

    #[test]
    fn cli_parses_all_workflow_subcommands() {
        let cli = Cli::try_parse_from([
            "cozy",
            "workflow",
            "run",
            "pipeline.wasm",
            "--input",
            "hero=./in.png",
            "--param",
            "steps=20",
            "--param",
            "style=noir",
            "--on",
            "gpu-pod",
            "--detach",
            "--json",
        ])
        .expect("workflow run parses");
        assert!(cli.json);

        Cli::try_parse_from(["cozy", "workflow", "watch", "wf-123"]).expect("watch parses");
        Cli::try_parse_from(["cozy", "workflow", "ls", "--on", "local"]).expect("ls parses");
        Cli::try_parse_from(["cozy", "workflow", "cancel", "wf-123"]).expect("cancel parses");
    }

    #[test]
    fn local_wasm_validation_rejects_raw_python_and_shell_scripts() {
        let dir = tempfile::tempdir().unwrap();
        let py = dir.path().join("bad.py");
        fs::write(&py, b"#!/usr/bin/env python3\nprint('hi')\n").unwrap();
        let err = read_wasm_file_validated(&py).unwrap_err();
        assert_eq!(err.code, "wasm_module_invalid");

        let sh = dir.path().join("bad.sh");
        fs::write(&sh, b"#!/bin/sh\necho hi\n").unwrap();
        let err = read_wasm_file_validated(&sh).unwrap_err();
        assert_eq!(err.code, "wasm_module_invalid");

        let wasm = dir.path().join("ok.wasm");
        fs::write(&wasm, b"\0asm\x01\x00\x00\x00").unwrap();
        let (bytes, sha) = read_wasm_file_validated(&wasm).unwrap();
        assert_eq!(bytes.len(), 8);
        assert_eq!(sha.len(), 64);
    }

    #[test]
    fn parse_params_decodes_json_and_falls_back_to_string() {
        let parsed = parse_params(&[
            "steps=28".into(),
            "fast=true".into(),
            "prompt=a moody portrait".into(),
        ])
        .unwrap();
        assert_eq!(parsed["steps"], serde_json::json!(28));
        assert_eq!(parsed["fast"], serde_json::json!(true));
        assert_eq!(parsed["prompt"], serde_json::json!("a moody portrait"));
    }
}
