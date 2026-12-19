//! Shared zero-mock journey harness: protected-path guard, real `cozy` subprocess runner,
//! RAII scratch project cleanup, RAII isolated Calcifer homes, RAII GPU limit guard, and
//! real CUDA graph parity telemetry verification.
use std::{
    ffi::OsStr,
    net::{Ipv4Addr, TcpListener},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use jiff::Timestamp;
use serde_json::{Value, json};
use thiserror::Error;

use crate::report::StepRecord;

/// Prefix required on every scratch project directory touched by `cozy-journeys`.
pub const SCRATCH_PREFIX: &str = "_journey_";

/// Errors returned by the journey harness and individual journeys.
#[derive(Debug, Error)]
pub enum JourneyError {
    #[error("protected-path guard refused operation: {0}")]
    Guard(String),
    #[error("command `{label}` failed (exit {exit_code}): {summary}")]
    CommandFailed {
        label: String,
        exit_code: i32,
        summary: String,
    },
    #[error("assertion failed: {0}")]
    Assertion(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Configuration shared across all journeys in one run.
#[derive(Clone, Debug)]
pub struct HarnessConfig {
    pub cozy_bin: PathBuf,
    pub isolated_home: bool,
    pub keep_on_failure: bool,
    pub machine: Option<String>,
    pub artifacts_dir: PathBuf,
    pub verify_graph: bool,
    pub image_tool: String,
    pub edit_tool: String,
    pub upscale_tool: String,
    pub video_tool: String,
    pub gpu_limit: String,
    pub interactive_sla_ms: u64,
    pub swap_engine: Option<String>,
    pub swap_strassen: Option<String>,
    pub git_sha: Option<String>,
}

/// Compact UTC timestamp safe for filenames (`YYYYMMDDTHHMMSSZ`).
pub fn utc_stamp() -> String {
    Timestamp::now()
        .strftime("%Y%m%dT%H%M%SZ")
        .to_string()
}

/// Cryptographically random lowercase hex string of `bytes_len * 2` characters.
pub fn random_hex(bytes_len: usize) -> String {
    let mut buf = vec![0u8; bytes_len];
    if getrandom::fill(&mut buf).is_err() {
        let nanos = Timestamp::now().as_nanosecond().to_le_bytes();
        for (idx, slot) in buf.iter_mut().enumerate() {
            *slot = nanos[idx % nanos.len()];
        }
    }
    hex::encode(buf)
}

/// Protected-path & environment guard run before any journey starts.
///
/// Refuses any `COZY_HOME` override in the process environment so real user `~/.cozy`
/// conventions are never bypassed or silently redirected.
pub fn guard_environment(isolated_home: bool) -> Result<(), JourneyError> {
    if std::env::var_os("COZY_HOME").is_some() {
        return Err(JourneyError::Guard(
            "COZY_HOME is set in the environment; unset COZY_HOME (cozy-journeys always invokes cozy through default ~/.cozy, or --isolated-home with ephemeral HOME in CI)".into(),
        ));
    }
    let _ = isolated_home;
    Ok(())
}

/// Verify that `path` is strictly a scratch project under `$TMPDIR` whose basename starts with `_journey_`.
pub fn assert_scratch_project_path(path: &Path) -> Result<(), JourneyError> {
    let name = path
        .file_name()
        .and_then(OsStr::to_str)
        .ok_or_else(|| JourneyError::Guard(format!("invalid path {}", path.display())))?;
    if !name.starts_with(SCRATCH_PREFIX) {
        return Err(JourneyError::Guard(format!(
            "refusing to touch non-scratch directory {} (basename must start with {SCRATCH_PREFIX:?})",
            path.display()
        )));
    }
    let tmp = std::env::temp_dir();
    let abs = std::path::absolute(path).map_err(JourneyError::Io)?;
    let abs_tmp = std::path::absolute(&tmp).map_err(JourneyError::Io)?;
    if !abs.starts_with(&abs_tmp) {
        return Err(JourneyError::Guard(format!(
            "refusing to touch scratch directory {} outside temp root {}",
            abs.display(),
            abs_tmp.display()
        )));
    }
    Ok(())
}

/// Execution environment for `cozy` subprocesses: either the user's real default `~/.cozy`
/// (live workstation mode) or an ephemeral isolated `HOME` (CI / two-Calcifer peer sync).
#[derive(Clone, Debug)]
pub struct CozyEnv {
    pub cozy_bin: PathBuf,
    pub isolated_root: Option<PathBuf>,
}

impl CozyEnv {
    pub fn from_config(config: &HarnessConfig, isolated_root: Option<PathBuf>) -> Self {
        Self {
            cozy_bin: config.cozy_bin.clone(),
            isolated_root,
        }
    }

    pub fn build_command(&self, args: &[&str], cwd: &Path) -> Command {
        let mut cmd = Command::new(&self.cozy_bin);
        cmd.args(args)
            .current_dir(cwd)
            .env_remove("COZY_HOME")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Some(root) = &self.isolated_root {
            let run_dir = root.join("run");
            let cache_dir = root.join("cache");
            let config_dir = root.join("config");
            let _ = std::fs::create_dir_all(&run_dir);
            let _ = std::fs::create_dir_all(&cache_dir);
            let _ = std::fs::create_dir_all(&config_dir);
            cmd.env("HOME", root)
                .env("XDG_RUNTIME_DIR", &run_dir)
                .env("XDG_CACHE_HOME", &cache_dir)
                .env("XDG_CONFIG_HOME", &config_dir);
        }
        cmd
    }
}

/// Real `cozy` CLI subprocess runner that records every step for the journey report.
#[derive(Clone)]
pub struct CozyRunner {
    env: CozyEnv,
    steps: Arc<Mutex<Vec<StepRecord>>>,
}

impl CozyRunner {
    pub fn new(env: CozyEnv) -> Self {
        Self {
            env,
            steps: Arc::new(Mutex::new(Vec::new())),
        }
    }

    pub fn env(&self) -> &CozyEnv {
        &self.env
    }

    /// Drain recorded steps for the final `JourneyReport`.
    pub fn take_steps(&self) -> Vec<StepRecord> {
        self.steps
            .lock()
            .map(|mut guard| std::mem::take(&mut *guard))
            .unwrap_or_default()
    }

    /// Execute `cozy <args>` in `cwd` and capture exact stdout, stderr, exit code, and duration.
    pub fn run_raw(
        &self,
        label: &str,
        args: &[&str],
        cwd: &Path,
    ) -> Result<StepRecord, JourneyError> {
        self.run_raw_with_stdin(label, args, cwd, None)
    }

    /// Execute `cozy <args>` in `cwd` with optional UTF-8 stdin payload.
    pub fn run_raw_with_stdin(
        &self,
        label: &str,
        args: &[&str],
        cwd: &Path,
        stdin_data: Option<&str>,
    ) -> Result<StepRecord, JourneyError> {
        let started = Instant::now();
        let mut cmd = self.env.build_command(args, cwd);
        if stdin_data.is_some() {
            cmd.stdin(Stdio::piped());
        }
        let mut child = cmd.spawn().map_err(|e| {
            JourneyError::Io(std::io::Error::new(
                e.kind(),
                format!("failed to spawn {:?} {:?}: {e}", self.env.cozy_bin, args),
            ))
        })?;
        if let Some(payload) = stdin_data
            && let Some(mut stdin) = child.stdin.take()
        {
            use std::io::Write as _;
            stdin.write_all(payload.as_bytes())?;
        }
        let output = child.wait_with_output()?;
        let duration_ms = started.elapsed().as_millis() as u64;
        let exit_code = output.status.code().unwrap_or(-1);
        let record = StepRecord {
            label: label.to_owned(),
            argv: std::iter::once(self.env.cozy_bin.display().to_string())
                .chain(args.iter().map(|s| (*s).to_owned()))
                .collect(),
            cwd: cwd.display().to_string(),
            exit_code,
            duration_ms,
            stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        };
        if let Ok(mut guard) = self.steps.lock() {
            guard.push(record.clone());
        }
        Ok(record)
    }

    /// Execute `cozy <args>` and require exit code 0.
    pub fn run_ok(
        &self,
        label: &str,
        args: &[&str],
        cwd: &Path,
    ) -> Result<StepRecord, JourneyError> {
        let rec = self.run_raw(label, args, cwd)?;
        if rec.exit_code != 0 {
            return Err(JourneyError::CommandFailed {
                label: label.to_owned(),
                exit_code: rec.exit_code,
                summary: compact_error(&rec),
            });
        }
        Ok(rec)
    }

    /// Execute `cozy <args>` with stdin and require exit code 0.
    pub fn run_ok_stdin(
        &self,
        label: &str,
        args: &[&str],
        cwd: &Path,
        stdin_data: &str,
    ) -> Result<StepRecord, JourneyError> {
        let rec = self.run_raw_with_stdin(label, args, cwd, Some(stdin_data))?;
        if rec.exit_code != 0 {
            return Err(JourneyError::CommandFailed {
                label: label.to_owned(),
                exit_code: rec.exit_code,
                summary: compact_error(&rec),
            });
        }
        Ok(rec)
    }

    /// Execute `cozy <args>` (caller should pass `--json`), require exit 0, and parse stdout JSON.
    pub fn run_json(
        &self,
        label: &str,
        args: &[&str],
        cwd: &Path,
    ) -> Result<Value, JourneyError> {
        let rec = self.run_ok(label, args, cwd)?;
        parse_last_json(&rec.stdout).map_err(|e| {
            JourneyError::Assertion(format!(
                "{label}: failed to parse JSON output ({e}); stdout={:?}",
                truncate(&rec.stdout, 400)
            ))
        })
    }

    /// Execute `cozy <args>` and require a non-zero exit code; returns the record.
    pub fn run_expect_fail(
        &self,
        label: &str,
        args: &[&str],
        cwd: &Path,
    ) -> Result<StepRecord, JourneyError> {
        let rec = self.run_raw(label, args, cwd)?;
        if rec.exit_code == 0 {
            return Err(JourneyError::Assertion(format!(
                "{label}: expected failure (non-zero exit), but command succeeded with stdout={:?}",
                truncate(&rec.stdout, 300)
            )));
        }
        Ok(rec)
    }
}

/// Extract structured JSON refusal error code (checking stdout then stderr).
pub fn refusal_code(rec: &StepRecord) -> Option<String> {
    for raw in [&rec.stdout, &rec.stderr] {
        if let Ok(val) = parse_last_json(raw) {
            if let Some(code) = val.get("code").and_then(Value::as_str) {
                return Some(code.to_owned());
            }
            if let Some(code) = val
                .get("error")
                .and_then(|e| e.get("code"))
                .and_then(Value::as_str)
            {
                return Some(code.to_owned());
            }
        }
    }
    None
}

/// Parse stdout that may contain single JSON document or NDJSON stream (takes final JSON value).
pub fn parse_last_json(raw: &str) -> Result<Value, serde_json::Error> {
    let trimmed = raw.trim();
    if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
        return Ok(val);
    }
    let mut last_err = None;
    let mut last_val = None;
    for line in trimmed.lines().rev() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        match serde_json::from_str::<Value>(line) {
            Ok(v) => {
                last_val = Some(v);
                break;
            }
            Err(e) => last_err = Some(e),
        }
    }
    if let Some(v) = last_val {
        Ok(v)
    } else {
        Err(last_err.unwrap_or_else(|| {
            serde_json::from_str::<Value>("").expect_err("empty string fails json")
        }))
    }
}

fn compact_error(rec: &StepRecord) -> String {
    let body = if !rec.stderr.trim().is_empty() {
        rec.stderr.trim()
    } else {
        rec.stdout.trim()
    };
    truncate(body, 500)
}

fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_owned()
    } else {
        let prefix: String = s.chars().take(max).collect();
        format!("{prefix}…")
    }
}

/// RAII scratch project under `$TMPDIR/cozy-journeys/_journey_<tag>_<hex>`.
///
/// Guarantees vault lock + directory cleanup on `Drop`, even on panic or early error return.
pub struct ScratchProject {
    pub path: PathBuf,
    pub support_dir: PathBuf,
    env: CozyEnv,
    keep_on_failure: bool,
    succeeded: bool,
}

impl ScratchProject {
    /// Allocate a fresh, non-existent `_journey_*` scratch project path + sibling support dir.
    pub fn allocate(
        tag: &str,
        env: CozyEnv,
        keep_on_failure: bool,
    ) -> Result<Self, JourneyError> {
        let base = std::env::temp_dir().join("cozy-journeys");
        std::fs::create_dir_all(&base)?;
        let id = format!("{SCRATCH_PREFIX}{tag}_{}_{}", utc_stamp(), random_hex(4));
        let path = base.join(&id);
        let support_dir = base.join(format!("{id}_support"));
        assert_scratch_project_path(&path)?;
        if path.exists() {
            return Err(JourneyError::Guard(format!(
                "scratch project path {} already exists",
                path.display()
            )));
        }
        std::fs::create_dir_all(&support_dir)?;
        Ok(Self {
            path,
            support_dir,
            env,
            keep_on_failure,
            succeeded: false,
        })
    }

    /// Mark the journey succeeded so Drop always removes scratch artifacts.
    pub fn mark_succeeded(&mut self) {
        self.succeeded = true;
    }

    /// Write a private file inside the sibling support directory (guaranteed outside the project dir).
    pub fn write_support_file(&self, filename: &str, contents: &str) -> Result<PathBuf, JourneyError> {
        let p = self.support_dir.join(filename);
        std::fs::write(&p, contents)?;
        Ok(p)
    }

    /// Path to a non-existent file inside the sibling support directory (for `--recovery-out`).
    pub fn fresh_support_path(&self, filename: &str) -> PathBuf {
        self.support_dir.join(filename)
    }
}

impl Drop for ScratchProject {
    fn drop(&mut self) {
        if assert_scratch_project_path(&self.path).is_err() {
            return;
        }
        // Always lock encrypted vaults before teardown so no FUSE/view mount leaks.
        if self.path.exists() {
            let mut lock_cmd = self.env.build_command(
                &["lock", &self.path.to_string_lossy()],
                &self.support_dir,
            );
            let _ = lock_cmd.output();
        }
        if self.succeeded || !self.keep_on_failure {
            let _ = std::fs::remove_dir_all(&self.path);
            let _ = std::fs::remove_dir_all(&self.support_dir);
        } else {
            eprintln!(
                "cozy-journeys: preserving failed scratch project at {} (vault locked)",
                self.path.display()
            );
        }
    }
}

/// Reserve an unused loopback TCP port on `127.0.0.1`.
pub fn free_loopback_port() -> Result<u16, JourneyError> {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
    Ok(listener.local_addr()?.port())
}

/// RAII isolated Calcifer home (`HOME=<tmp>`, never `COZY_HOME`) on an ephemeral loopback port.
///
/// Stops its Calcifer daemon cleanly on `Drop`.
pub struct IsolatedHome {
    dir: tempfile::TempDir,
    env: CozyEnv,
    port: u16,
}

impl IsolatedHome {
    pub fn start(cozy_bin: &Path) -> Result<Self, JourneyError> {
        Self::start_with_config(cozy_bin, None)
    }

    pub fn start_with_config(
        cozy_bin: &Path,
        config_toml: Option<&str>,
    ) -> Result<Self, JourneyError> {
        let dir = tempfile::Builder::new()
            .prefix("_journey_home_")
            .tempdir()?;
        if let Some(cfg) = config_toml {
            let cozy_dir = dir.path().join(".cozy");
            std::fs::create_dir_all(&cozy_dir)?;
            std::fs::write(cozy_dir.join("config.toml"), cfg)?;
        }
        let port = free_loopback_port()?;
        let env = CozyEnv {
            cozy_bin: cozy_bin.to_path_buf(),
            isolated_root: Some(dir.path().to_path_buf()),
        };
        let port_str = port.to_string();
        let output = env
            .build_command(&["open", "--port", &port_str, "--json"], dir.path())
            .output()?;
        if !output.status.success() {
            return Err(JourneyError::CommandFailed {
                label: "isolated calcifer startup".into(),
                exit_code: output.status.code().unwrap_or(-1),
                summary: String::from_utf8_lossy(&output.stderr).into_owned(),
            });
        }
        Ok(Self { dir, env, port })
    }

    pub fn path(&self) -> &Path {
        self.dir.path()
    }

    pub fn env(&self) -> CozyEnv {
        self.env.clone()
    }

    pub fn port(&self) -> u16 {
        self.port
    }
}

impl Drop for IsolatedHome {
    fn drop(&mut self) {
        // Read Calcifer holder PID in the isolated home's runtime dir and send SIGTERM cleanly.
        let holder = self.dir.path().join(".cozy/run/calcifer.lock.holder");
        if let Ok(raw) = std::fs::read_to_string(&holder)
            && let Ok(val) = serde_json::from_str::<Value>(&raw)
            && let Some(pid) = val.get("pid").and_then(Value::as_u64)
        {
            let _ = Command::new("kill")
                .args(["-TERM", &pid.to_string()])
                .status();
            std::thread::sleep(Duration::from_millis(150));
        }
    }
}

/// Read the machine's current GPU memory limit in bytes from `cozy machine show --json`
/// (`0` means unlimited / `off`).
pub fn read_machine_gpu_limit_bytes(
    runner: &CozyRunner,
    machine: &str,
    cwd: &Path,
    label: &str,
) -> Result<u64, JourneyError> {
    let shown = runner.run_json(label, &["machine", "show", machine, "--json"], cwd)?;
    let gpus = shown
        .pointer("/status/gpus")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            JourneyError::Assertion(format!(
                "{label}: machine {machine} status.gpus missing from machine show output: {shown}"
            ))
        })?;
    if gpus.is_empty() {
        return Err(JourneyError::Assertion(format!(
            "{label}: machine {machine} reported 0 GPUs in status.gpus"
        )));
    }
    let limit = gpus
        .iter()
        .filter_map(|g| g.get("memory_limit_bytes").and_then(Value::as_u64))
        .find(|&b| b > 0)
        .unwrap_or(0);
    Ok(limit)
}

/// RAII guard that captures a machine's **prior** `--gpu-memory-limit`, applies a new limit,
/// and restores that exact prior limit via [`GpuLimitGuard::restore`] (with a fallback on `Drop`).
pub struct GpuLimitGuard {
    machine: String,
    prior_limit_bytes: u64,
    prior_limit_arg: String,
    applied_limit_bytes: u64,
    env: CozyEnv,
    cwd: PathBuf,
    restored: bool,
}

impl GpuLimitGuard {
    pub fn set(
        runner: &CozyRunner,
        machine: &str,
        limit: &str,
        cwd: &Path,
    ) -> Result<Self, JourneyError> {
        let expected_limit_bytes = if limit.eq_ignore_ascii_case("off") {
            0
        } else {
            api::config::parse_size(limit).map_err(|e| {
                JourneyError::Assertion(format!("invalid --gpu-limit {limit:?}: {e}"))
            })?
        };
        let prior_limit_bytes = read_machine_gpu_limit_bytes(
            runner,
            machine,
            cwd,
            "capture prior gpu memory limit",
        )?;
        let prior_limit_arg = if prior_limit_bytes == 0 {
            "off".to_owned()
        } else {
            format!("{prior_limit_bytes}B")
        };

        runner.run_ok(
            "set gpu memory limit",
            &["machine", "update", machine, "--gpu-memory-limit", limit],
            cwd,
        )?;

        let observed = read_machine_gpu_limit_bytes(
            runner,
            machine,
            cwd,
            "verify applied gpu memory limit",
        )?;
        if expected_limit_bytes > 0 && observed != expected_limit_bytes {
            // Immediately try to restore prior limit before failing!
            let _ = runner.run_raw(
                "rollback gpu memory limit after mismatch",
                &[
                    "machine",
                    "update",
                    machine,
                    "--gpu-memory-limit",
                    &prior_limit_arg,
                ],
                cwd,
            );
            return Err(JourneyError::Assertion(format!(
                "machine {machine} reported memory_limit_bytes={observed} after setting --gpu-memory-limit {limit} (expected {expected_limit_bytes})"
            )));
        }

        Ok(Self {
            machine: machine.to_owned(),
            prior_limit_bytes,
            prior_limit_arg,
            applied_limit_bytes: observed,
            env: runner.env().clone(),
            cwd: cwd.to_path_buf(),
            restored: false,
        })
    }

    pub fn prior_limit_bytes(&self) -> u64 {
        self.prior_limit_bytes
    }

    pub fn prior_limit_arg(&self) -> &str {
        &self.prior_limit_arg
    }

    pub fn applied_limit_bytes(&self) -> u64 {
        self.applied_limit_bytes
    }

    /// Explicitly restore the machine's exact prior GPU memory limit and surface any failure.
    pub fn restore(mut self, runner: &CozyRunner) -> Result<(), JourneyError> {
        runner.run_ok(
            "restore prior gpu memory limit",
            &[
                "machine",
                "update",
                &self.machine,
                "--gpu-memory-limit",
                &self.prior_limit_arg,
            ],
            &self.cwd,
        )?;
        let after = read_machine_gpu_limit_bytes(
            runner,
            &self.machine,
            &self.cwd,
            "verify restored prior gpu memory limit",
        )?;
        self.restored = true;
        if after != self.prior_limit_bytes {
            return Err(JourneyError::Assertion(format!(
                "failed to restore prior GPU memory limit on {}: expected {} bytes ({}), observed {} bytes",
                self.machine, self.prior_limit_bytes, self.prior_limit_arg, after
            )));
        }
        Ok(())
    }
}

impl Drop for GpuLimitGuard {
    fn drop(&mut self) {
        if self.restored {
            return;
        }
        match self
            .env
            .build_command(
                &[
                    "machine",
                    "update",
                    &self.machine,
                    "--gpu-memory-limit",
                    &self.prior_limit_arg,
                ],
                &self.cwd,
            )
            .output()
        {
            Ok(out) if out.status.success() => {}
            Ok(out) => {
                eprintln!(
                    "cozy-journeys: ERROR: GpuLimitGuard failed to restore --gpu-memory-limit {} on {} during Drop (exit {:?}): {}",
                    self.prior_limit_arg,
                    self.machine,
                    out.status.code(),
                    String::from_utf8_lossy(&out.stderr).trim()
                );
            }
            Err(err) => {
                eprintln!(
                    "cozy-journeys: ERROR: GpuLimitGuard failed to spawn restore command (--gpu-memory-limit {} on {}) during Drop: {err}",
                    self.prior_limit_arg, self.machine
                );
            }
        }
    }
}

/// Inspect real runtime telemetry and machine logs for proof of CUDA graph parity verification.
///
/// Never claims `verified: true` merely because `--verify-graph` was passed: if `--verify-graph`
/// is requested against a build or machine that does not emit real CUDA graph parity audit
/// telemetry (or emits a `replay_mismatch`), fails closed with an explicit actionable error.
pub fn verify_graph_parity_evidence(
    runner: &CozyRunner,
    project_dir: &Path,
    machine: &str,
    run_numbers: &[u64],
    requested: bool,
) -> Result<Value, JourneyError> {
    if !requested {
        return Ok(json!({
            "requested": false,
            "verified": false,
        }));
    }
    if run_numbers.is_empty() {
        return Err(JourneyError::Assertion(
            "--verify-graph requested, but no GPU run IDs were recorded to verify graph parity telemetry".into(),
        ));
    }

    let mut telemetry_hits: Vec<Value> = Vec::new();
    let mut mismatches: Vec<String> = Vec::new();

    for &run_num in run_numbers {
        let run_str = run_num.to_string();
        let full = runner.run_json(
            &format!("inspect run {run_num} for CUDA graph parity telemetry"),
            &["run", "show", &run_str, "--full", "--json"],
            project_dir,
        )?;
        // Check for any explicit replay_mismatch in warnings/reason/measurements.
        let full_text = full.to_string();
        if full_text.contains("replay_mismatch") {
            mismatches.push(format!("run {run_num} reported replay_mismatch"));
        }
        if let Some(meas) = full.get("measurements") {
            if let Some(audit) = meas
                .get("cuda_graph_audit")
                .or_else(|| meas.get("graph_parity"))
                .or_else(|| meas.get("cuda_graph_replay_audit"))
            {
                let passed = audit
                    .get("passed")
                    .or_else(|| audit.get("verified"))
                    .and_then(Value::as_bool);
                let checked = audit
                    .get("replays_audited")
                    .or_else(|| audit.get("checked"))
                    .or_else(|| audit.get("verified_replays"))
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                let bad = audit
                    .get("mismatches")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                if bad > 0 || passed == Some(false) {
                    mismatches.push(format!("run {run_num} failed CUDA graph audit: {audit}"));
                } else if passed == Some(true) || checked > 0 {
                    telemetry_hits.push(json!({
                        "source": "run.measurements",
                        "run": run_num,
                        "audit": audit,
                    }));
                }
            }
            if let Some(obs) = meas.get("observations").and_then(Value::as_array) {
                for row in obs {
                    let name = row.get("name").and_then(Value::as_str).unwrap_or_default();
                    if name.contains("cuda_graph_audit")
                        || name.contains("graph_parity")
                        || name.contains("replay_audit")
                    {
                        telemetry_hits.push(json!({
                            "source": "run.measurements.observations",
                            "run": run_num,
                            "observation": row,
                        }));
                    }
                }
            }
        }
    }

    let logs = runner.run_raw(
        "inspect machine logs for CUDA graph parity audit",
        &["machine", "logs", machine, "--lines", "250"],
        project_dir,
    )?;
    let combined_logs = format!("{}\n{}", logs.stdout, logs.stderr);
    for line in combined_logs.lines() {
        let lower = line.to_ascii_lowercase();
        if lower.contains("replay_mismatch") {
            mismatches.push(format!("machine log mismatch: {}", truncate(line.trim(), 200)));
        } else if (lower.contains("cuda_graph_replay_audit")
            || lower.contains("graph_parity_verified")
            || lower.contains("cuda graph replay audit"))
            && (lower.contains("verified")
                || lower.contains("passed")
                || lower.contains("ok")
                || lower.contains("audited="))
            && !lower.contains("cuda_graph_replay_audit\": false")
            && !lower.contains("cuda_graph_replay_audit=false")
        {
            telemetry_hits.push(json!({
                "source": "machine.logs",
                "line": truncate(line.trim(), 240),
            }));
        }
    }

    if !mismatches.is_empty() {
        return Err(JourneyError::Assertion(format!(
            "--verify-graph detected CUDA graph replay mismatch(es) on {machine}: {}",
            mismatches.join("; ")
        )));
    }
    if telemetry_hits.is_empty() {
        return Err(JourneyError::Assertion(format!(
            "--verify-graph was requested, but neither run telemetry (runs {run_numbers:?}) nor machine logs on `{machine}` emitted CUDA graph parity audit verification evidence. Enable `dev = true` and `machine.cuda_graph_replay_audit = true` on `{machine}` with a runtime build that emits graph-parity verification telemetry, or omit `--verify-graph`."
        )));
    }

    Ok(json!({
        "requested": true,
        "verified": true,
        "evidence_count": telemetry_hits.len(),
        "evidence": telemetry_hits,
    }))
}

/// Recursively scan all files under `root` and return any file paths containing `needle` in raw bytes.
pub fn scan_dir_for_plaintext(root: &Path, needle: &[u8]) -> Result<Vec<PathBuf>, JourneyError> {
    let mut hits = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let entries = match std::fs::read_dir(&dir) {
            Ok(e) => e,
            Err(_) => continue,
        };
        for entry in entries.flatten() {
            let p = entry.path();
            let ft = match entry.file_type() {
                Ok(ft) => ft,
                Err(_) => continue,
            };
            if ft.is_symlink() {
                continue;
            }
            if ft.is_dir() {
                stack.push(p);
            } else if ft.is_file()
                && !needle.is_empty()
                && let Ok(bytes) = std::fs::read(&p)
                && bytes.windows(needle.len()).any(|w| w == needle)
            {
                hits.push(p);
            }
        }
    }
    Ok(hits)
}

/// Build an HTTP client for checking live Calcifer/Web UI endpoints.
pub fn http_client() -> Result<reqwest::Client, JourneyError> {
    reqwest::Client::builder()
        .timeout(Duration::from_secs(15))
        .build()
        .map_err(|e| JourneyError::Assertion(format!("http client build failed: {e}")))
}
