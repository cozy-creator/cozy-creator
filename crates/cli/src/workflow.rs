//! `cozy workflow`: launch, watch, list, and cancel detached sandboxed `.wasm` workflows
//! (`WORKFLOWS_V1`, `#4590`).
//!
//! Owner decision (2026-12-15): strictly accepts compiled `.wasm` Component Model binaries
//! (`\0asm` magic). Raw `.py`/`.sh` host execution on Engine is never accepted.
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, OpenOptions},
    io::Read as _,
    path::{Path, PathBuf},
    process::ExitCode,
};

use api::{
    calcifer::{
        MAX_WORKFLOW_WASM_BYTES, WorkflowEvent, WorkflowEventKind, WorkflowList, WorkflowOutput,
        WorkflowRequest, WorkflowState, WorkflowStatus, validate_wasm_workflow_bytes,
    },
    error::{Error, Kind, exit_code},
};
use base64::Engine as _;
use clap::Subcommand;

use crate::{
    Context,
    calcifer_client::{self, WorkflowOutputTarget},
    output,
};

#[derive(clap::Args, Debug)]
pub(crate) struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Launch a compiled sandboxed `.wasm` workflow on a machine.
    Run {
        /// Path to the compiled `.wasm` workflow component (`cozy:workflow@0.2.0`).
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
        /// Download emitted workflow outputs to this file (single output) or directory.
        #[arg(
            short = 'o',
            long = "output",
            visible_alias = "out",
            value_name = "PATH",
            conflicts_with = "detach"
        )]
        output: Option<PathBuf>,
    },
    /// Stream live RAM-only logs, steps, and outputs for a detached `.wasm` workflow.
    Watch {
        /// Workflow ID (for example `wf-...`).
        id: String,
        /// Machine hosting the workflow (optional when Calcifer already tracks the ID).
        #[arg(long, value_name = "MACHINE")]
        on: Option<String>,
        /// Download emitted workflow outputs to this file (single output) or directory.
        #[arg(
            short = 'o',
            long = "output",
            visible_alias = "out",
            value_name = "PATH"
        )]
        output: Option<PathBuf>,
    },
    /// Download an emitted output from a detached `.wasm` workflow.
    Output {
        /// Workflow ID (for example `wf-...`).
        id: String,
        /// Emitted output name (for example `final`).
        name: String,
        /// Machine hosting the workflow (optional when Calcifer already tracks the ID).
        #[arg(long, value_name = "MACHINE")]
        on: Option<String>,
        /// Destination file path or directory (defaults to current directory).
        #[arg(
            short = 'o',
            long = "output",
            visible_alias = "out",
            value_name = "PATH"
        )]
        output: Option<PathBuf>,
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
            output,
        } => {
            run(
                ctx,
                &file,
                &inputs,
                &params,
                on,
                detach,
                timeout,
                name,
                output.as_deref(),
            )
            .await
        }
        Command::Watch { id, on, output } => {
            watch(ctx, &id, on.as_deref(), output.as_deref()).await
        }
        Command::Output {
            id,
            name,
            on,
            output,
        } => fetch_output(ctx, &id, &name, on.as_deref(), output.as_deref()).await,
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

#[derive(Debug, PartialEq, Eq)]
enum WorkflowInput {
    ArtifactRef(String),
    LocalFile(PathBuf),
}

fn is_valid_artifact_ref(value: &str) -> bool {
    value
        .strip_prefix("artifact:")
        .and_then(|s| s.parse::<api::ids::Digest>().ok())
        .is_some()
}

fn parse_inputs(
    raw_inputs: &[String],
    cwd: &Path,
    user_home: &Path,
) -> Result<BTreeMap<String, WorkflowInput>, Error> {
    let mut map = BTreeMap::new();
    for entry in raw_inputs {
        let (k, v) = parse_kv(entry, "--input")?;
        if v.starts_with("artifact:") {
            if !is_valid_artifact_ref(&v) {
                return Err(Error::validation(
                    "workflow_input_invalid",
                    format!(
                        "--input {k} has invalid artifact reference {v:?}; expected artifact:sha256:<64 lowercase hex>"
                    ),
                ));
            }
            map.insert(k, WorkflowInput::ArtifactRef(v));
            continue;
        }
        if v.starts_with("run:") || v.starts_with("attempt:") {
            return Err(Error::validation(
                "workflow_input_invalid",
                format!(
                    "--input {k} cannot use {v:?} as an initial workflow input (run: and attempt: references only resolve child runs produced inside the same workflow); pass a local file path or artifact:sha256:<64 lowercase hex>"
                ),
            ));
        }
        let path = api::target::spelled(&v, cwd, user_home);
        if !path.is_file() {
            return Err(Error::validation(
                "workflow_input_unreadable",
                format!(
                    "--input {k} requires a readable file or artifact:sha256:<64 lowercase hex> reference, got {v:?}"
                ),
            ));
        }
        map.insert(k, WorkflowInput::LocalFile(path));
    }
    Ok(map)
}

// Stage through the same file store and project-scope checks as ordinary run inputs.
// The client is the only process that ever opens a user-supplied path.
async fn stage_inputs(ctx: &Context, raw: &[String]) -> Result<BTreeMap<String, String>, Error> {
    let cwd = std::env::current_dir()
        .map_err(|e| Error::new(Kind::Internal, "cwd", format!("the working directory: {e}")))?;
    let parsed = parse_inputs(raw, &cwd, &ctx.user_home)?;
    let needs_staging = parsed
        .values()
        .any(|input| matches!(input, WorkflowInput::LocalFile(_)));
    let sender = if needs_staging {
        Some(crate::send::Sender::new(ctx).await?.quiet())
    } else {
        None
    };
    let mut inputs = BTreeMap::new();
    for (k, input) in parsed {
        let wire = match input {
            WorkflowInput::ArtifactRef(value) => value,
            WorkflowInput::LocalFile(path) => {
                let digest = sender
                    .as_ref()
                    .expect("sender initialized when local files present")
                    .file(&path)
                    .await?;
                format!("{}{digest}", api::workflow::STAGED_INPUT_PREFIX)
            }
        };
        inputs.insert(k, wire);
    }
    Ok(inputs)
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
    download_to: Option<&Path>,
) -> Result<ExitCode, Error> {
    let (bytes, sha256) = read_wasm_file_validated(file)?;
    let params = parse_params(raw_params)?;
    let inputs = stage_inputs(ctx, raw_inputs).await?;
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
        download_to,
    )
    .await
}

async fn watch(
    ctx: &Context,
    id: &str,
    on: Option<&str>,
    download_to: Option<&Path>,
) -> Result<ExitCode, Error> {
    let client = ctx.calcifer().await?;
    watch_stream(ctx, &client, id, on, download_to).await
}

async fn watch_stream(
    ctx: &Context,
    client: &calcifer_client::Client,
    id: &str,
    on: Option<&str>,
    download_to: Option<&Path>,
) -> Result<ExitCode, Error> {
    let base_path = calcifer_client::path(&["v1", "workflows", id]);
    let stream_path = with_machine_query(base_path, on);
    let mut stream = client.watch::<WorkflowEvent>(&stream_path).await?;
    let mut final_state: Option<WorkflowState> = None;
    while let Some(ev) = stream.next().await {
        if ctx.json {
            if output::try_ndjson(&workflow_ndjson_event(&ev))? == output::StdoutState::Closed {
                return Ok(ExitCode::SUCCESS);
            }
        } else {
            render_event(&ev);
        }
        if let WorkflowEventKind::Done { state } = ev.kind {
            final_state = Some(state);
            break;
        }
    }
    let Some(state) = final_state else {
        return Err(Error::new(
            Kind::Unavailable,
            "workflow_stream_closed",
            format!("workflow {id} stream closed before reporting a final status"),
        )
        .next(format!("cozy workflow watch {id}")));
    };
    if state.status != WorkflowStatus::Succeeded {
        return Ok(ExitCode::from(exit_code::INTERNAL as u8));
    }
    if let Some(dest) = download_to {
        let machine = state.machine.as_deref().or(on);
        download_emitted_outputs(ctx, client, id, &state.outputs, machine, dest).await?;
    }
    Ok(ExitCode::SUCCESS)
}

fn with_machine_query(base: String, on: Option<&str>) -> String {
    match on.map(str::trim).filter(|s| !s.is_empty()) {
        Some(machine) => format!(
            "{base}?machine={}",
            url::form_urlencoded::byte_serialize(machine.as_bytes()).collect::<String>()
        ),
        None => base,
    }
}

fn sanitize_output_stem(name: &str) -> String {
    let clean: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = clean.trim_matches('.');
    if trimmed.is_empty() {
        "output".to_owned()
    } else {
        trimmed.to_owned()
    }
}

fn looks_like_dir(path: &Path) -> bool {
    let raw = path.to_string_lossy();
    raw.ends_with('/')
        || raw.ends_with('\\')
        || path.is_dir()
        || (!path.is_file() && path.extension().is_none())
}

fn validate_output_dest(id: &str, count: usize, dest: &Path) -> Result<bool, Error> {
    if count > 1 && !looks_like_dir(dest) {
        return Err(Error::new(
            Kind::Usage,
            "output_must_be_directory",
            format!(
                "workflow {id} emitted {count} outputs; multiple outputs require a directory path instead of {}",
                dest.display()
            ),
        ));
    }
    Ok(count == 1 && !looks_like_dir(dest))
}

fn unique_emitted_outputs(outputs: &[WorkflowOutput]) -> Vec<&WorkflowOutput> {
    let mut unique: Vec<&WorkflowOutput> = Vec::new();
    for out in outputs {
        unique.retain(|prev| prev.name != out.name);
        unique.push(out);
    }
    unique
}

async fn download_emitted_outputs(
    ctx: &Context,
    client: &calcifer_client::Client,
    id: &str,
    outputs: &[WorkflowOutput],
    on: Option<&str>,
    dest: &Path,
) -> Result<(), Error> {
    let unique = unique_emitted_outputs(outputs);
    if unique.is_empty() {
        if !ctx.json {
            output::say(ctx, "No workflow outputs emitted.");
        }
        return Ok(());
    }
    let single_file = validate_output_dest(id, unique.len(), dest)?;
    let mut used_names = BTreeSet::new();
    for out in unique {
        let route = with_machine_query(
            calcifer_client::path(&["v1", "workflows", id, "outputs", &out.name]),
            on,
        );
        let stem = sanitize_output_stem(&out.name);
        let target = if single_file {
            WorkflowOutputTarget::File(dest)
        } else {
            WorkflowOutputTarget::Dir {
                dir: dest,
                stem: &stem,
                avoid: &used_names,
            }
        };
        let (saved, _, _) = client.download_workflow_output(&route, target).await?;
        if let Some(file_name) = saved.file_name().and_then(|n| n.to_str()) {
            used_names.insert(file_name.to_ascii_lowercase());
        }
        if !ctx.json {
            let abs = std::path::absolute(&saved).unwrap_or(saved);
            output::say(ctx, &format!("{}: {}", out.name, output::link(ctx, &abs)));
        }
    }
    Ok(())
}

async fn fetch_output(
    ctx: &Context,
    id: &str,
    name: &str,
    on: Option<&str>,
    dest: Option<&Path>,
) -> Result<ExitCode, Error> {
    let client = ctx.calcifer().await?;
    let route = with_machine_query(
        calcifer_client::path(&["v1", "workflows", id, "outputs", name]),
        on,
    );
    let stem = sanitize_output_stem(name);
    let empty = BTreeSet::new();
    let target = match dest {
        Some(path) if !looks_like_dir(path) => WorkflowOutputTarget::File(path),
        Some(dir) => WorkflowOutputTarget::Dir {
            dir,
            stem: &stem,
            avoid: &empty,
        },
        None => WorkflowOutputTarget::Dir {
            dir: Path::new("."),
            stem: &stem,
            avoid: &empty,
        },
    };
    let (saved, written, media_type) = client.download_workflow_output(&route, target).await?;
    let abs = std::path::absolute(&saved).unwrap_or(saved);
    if ctx.json {
        output::json(&serde_json::json!({
            "id": id,
            "name": name,
            "path": abs.display().to_string(),
            "bytes": written,
            "media_type": media_type,
        }));
    } else {
        output::say(ctx, &format!("{name}: {}", output::link(ctx, &abs)));
    }
    Ok(ExitCode::SUCCESS)
}

fn workflow_ndjson_event(ev: &WorkflowEvent) -> output::TypedEvent<&WorkflowEvent> {
    let kind = match &ev.kind {
        WorkflowEventKind::Status { .. } => "workflow.status",
        WorkflowEventKind::Log { .. } => "workflow.log",
        WorkflowEventKind::Progress { .. } => "workflow.progress",
        WorkflowEventKind::Step { .. } => "workflow.step",
        WorkflowEventKind::Output { .. } => "workflow.output",
        WorkflowEventKind::Done { .. } => "workflow.done",
    };
    output::TypedEvent { kind, payload: ev }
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
        WorkflowEventKind::Progress {
            stage,
            fraction,
            detail,
        } => {
            let pct = fraction
                .map(|f| format!(" ({:.0}%)", f.clamp(0.0, 1.0) * 100.0))
                .unwrap_or_default();
            let suffix = detail
                .as_deref()
                .filter(|d| !d.is_empty())
                .map(|d| format!(": {d}"))
                .unwrap_or_default();
            anstream::println!("progress {stage}{pct}{suffix}");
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
    fn validate_local_files_before_any_upload_and_keep_machine_refs() {
        let tmp = tempfile::tempdir().unwrap();
        let cwd = tmp.path().join("cwd");
        let home = tmp.path().join("home");
        fs::create_dir_all(&cwd).unwrap();
        fs::create_dir_all(&home).unwrap();

        let file = cwd.join("img=a.png");
        let input = format!("hero={}", file.display());
        assert!(parse_inputs(std::slice::from_ref(&input), &cwd, &home).is_err());
        assert!(parse_inputs(&[format!("hero={}", cwd.display())], &cwd, &home).is_err());

        fs::write(&file, b"hero").unwrap();
        let home_file = home.join("in.png");
        fs::write(&home_file, b"from-home").unwrap();

        let reference = format!("artifact:{}", api::ids::Digest::of(b"remote"));
        let inputs = parse_inputs(
            &[
                input,
                "tilde=~/in.png".to_owned(),
                "rel=img=a.png".to_owned(),
                format!("other={reference}"),
            ],
            &cwd,
            &home,
        )
        .unwrap();
        assert_eq!(inputs["hero"], WorkflowInput::LocalFile(file.clone()));
        assert_eq!(inputs["tilde"], WorkflowInput::LocalFile(home_file));
        assert_eq!(inputs["rel"], WorkflowInput::LocalFile(file));
        assert_eq!(inputs["other"], WorkflowInput::ArtifactRef(reference));
    }

    #[test]
    fn parse_inputs_rejects_malformed_and_unusable_refs() {
        let tmp = tempfile::tempdir().unwrap();
        for bad in [
            "hero=artifact:bad",
            "hero=artifact:sha256:nothex",
            "hero=artifact:sha256:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
            "hero=attempt:1",
            "hero=attempt:r1/image/0",
            "hero=run:wf-1/outputs/image",
        ] {
            let err = parse_inputs(&[bad.to_owned()], tmp.path(), tmp.path()).unwrap_err();
            assert_eq!(
                err.code, "workflow_input_invalid",
                "expected workflow_input_invalid for {bad:?}, got {err:?}"
            );
        }
    }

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
        Cli::try_parse_from(["cozy", "workflow", "watch", "wf-123", "--out", "./out"])
            .expect("watch --out parses");
        Cli::try_parse_from([
            "cozy",
            "workflow",
            "run",
            "pipeline.wasm",
            "-o",
            "./out.png",
        ])
        .expect("run -o parses");
        assert!(
            Cli::try_parse_from([
                "cozy",
                "workflow",
                "run",
                "pipeline.wasm",
                "--detach",
                "-o",
                "./out",
            ])
            .is_err()
        );
        Cli::try_parse_from([
            "cozy",
            "workflow",
            "output",
            "wf-123",
            "final",
            "--on",
            "gpu-pod",
            "-o",
            "./final.png",
        ])
        .expect("output parses");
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

    #[test]
    fn output_naming_collision_disambiguation_and_multi_output_dest_validation() {
        use std::collections::BTreeSet;

        assert_eq!(sanitize_output_stem("frames[0]"), "frames_0_");
        assert_eq!(sanitize_output_stem("..."), "output");
        assert_eq!(sanitize_output_stem("final.png"), "final.png");

        // Extension check must require an actual dot separator (`png` != `.png`).
        let mut avoid = BTreeSet::new();
        assert_eq!(
            calcifer_client::resolve_workflow_output_file_name("png", "image/png", &avoid),
            "png.png"
        );
        assert_eq!(
            calcifer_client::resolve_workflow_output_file_name("final.png", "image/png", &avoid),
            "final.png"
        );

        // Collisions after sanitization (`frames[0]` vs `frames_0_`) and after extension
        // inference (`final.png` vs `final`) disambiguate with deterministic `-2`, `-3`, ...
        let s1 = calcifer_client::resolve_workflow_output_file_name(
            &sanitize_output_stem("frames[0]"),
            "image/png",
            &avoid,
        );
        assert_eq!(s1, "frames_0_.png");
        avoid.insert(s1.to_ascii_lowercase());
        let s2 = calcifer_client::resolve_workflow_output_file_name(
            &sanitize_output_stem("frames_0_"),
            "image/png",
            &avoid,
        );
        assert_eq!(s2, "frames_0_-2.png");

        let mut avoid2 = BTreeSet::new();
        let f1 =
            calcifer_client::resolve_workflow_output_file_name("final.png", "image/png", &avoid2);
        assert_eq!(f1, "final.png");
        avoid2.insert(f1.to_ascii_lowercase());
        let f2 = calcifer_client::resolve_workflow_output_file_name("final", "image/png", &avoid2);
        assert_eq!(f2, "final-2.png");

        // Nonexistent path with extension like `./out.png` must be refused when >1 outputs exist.
        let dir = tempfile::tempdir().unwrap();
        let file_like = dir.path().join("out.png");
        let err = validate_output_dest("wf-1", 2, &file_like).unwrap_err();
        assert_eq!(err.kind, Kind::Usage);
        assert!(
            err.message
                .contains("multiple outputs require a directory path"),
            "{}",
            err.message
        );
        assert!(!validate_output_dest("wf-1", 2, dir.path()).unwrap());
        assert!(!validate_output_dest("wf-1", 2, &dir.path().join("new_dir")).unwrap());
        assert!(validate_output_dest("wf-1", 1, &file_like).unwrap());
    }

    #[test]
    fn workflow_ndjson_events_carry_type_discriminator_for_every_variant() {
        let state = WorkflowState {
            id: "wf-123".into(),
            name: "pipeline.wasm".into(),
            status: WorkflowStatus::Running,
            wasm_sha256: "a".repeat(64),
            started_at_ms: 1000,
            ..Default::default()
        };
        let done_state = WorkflowState {
            status: WorkflowStatus::Succeeded,
            finished_at_ms: Some(2000),
            ..state.clone()
        };
        let cases = [
            (
                WorkflowEventKind::Status {
                    state: state.clone(),
                },
                "workflow.status",
                "status",
            ),
            (
                WorkflowEventKind::Log {
                    level: "info".into(),
                    message: "line 1\nline 2".into(),
                },
                "workflow.log",
                "log",
            ),
            (
                WorkflowEventKind::Step {
                    target: "sdxl/generate".into(),
                    run_id: "wf-123-step-1".into(),
                    status: "completed".into(),
                },
                "workflow.step",
                "step",
            ),
            (
                WorkflowEventKind::Output {
                    name: "final".into(),
                    artifact_ref: "attempt:r1/image/0".into(),
                },
                "workflow.output",
                "output",
            ),
            (
                WorkflowEventKind::Done { state: done_state },
                "workflow.done",
                "done",
            ),
        ];

        for (seq, (kind, expected_type, expected_event)) in cases.into_iter().enumerate() {
            let ev = WorkflowEvent {
                seq: seq as u64 + 1,
                at_ms: 1000 + seq as i64,
                kind,
            };
            let line = output::format_ndjson(&workflow_ndjson_event(&ev));
            assert!(
                !line.contains('\n'),
                "NDJSON line must be single-line: {line}"
            );
            let parsed: serde_json::Value = serde_json::from_str(&line).unwrap();
            assert_eq!(parsed["type"], expected_type);
            assert_eq!(parsed["event"], expected_event);
            assert_eq!(parsed["seq"], seq as u64 + 1);
            let round_trip: WorkflowEvent = serde_json::from_str(&line).unwrap();
            assert_eq!(round_trip, ev);
        }
    }
}
