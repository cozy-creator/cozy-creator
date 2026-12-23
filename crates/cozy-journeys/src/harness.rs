//! Shared zero-mock journey harness: protected-path guard, real `cozy` subprocess runner,
//! RAII scratch project cleanup, RAII isolated Calcifer homes, RAII GPU limit guard, and
//! real CUDA graph parity telemetry verification.
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    ffi::OsStr,
    net::{Ipv4Addr, TcpListener},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use jiff::Timestamp;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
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
    pub verify_plan: bool,
    pub image_tool: String,
    pub edit_tool: String,
    pub upscale_tool: String,
    pub video_tool: String,
    pub gpu_limit: String,
    pub interactive_sla_ms: u64,
    pub swap_engine: Option<String>,
    pub swap_strassen: Option<String>,
    pub candidate_engine: Option<String>,
    pub candidate_sidecar: Option<String>,
    pub expected_schema_hash: Option<String>,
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

pub(crate) fn compact_error(rec: &StepRecord) -> String {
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

/// Policy governing CUDA graph replay, eager-vs-replay parity, and shape-change recapture checks
/// (`M01`, `M02`, `M03`).
#[derive(Clone, Copy, Debug)]
pub struct GraphParityPolicy {
    /// Minimum total `graph_replays` required across the inspected runs (default `1` — fails on 0).
    pub min_replays: u64,
    /// Absolute tolerance for element-wise eager-vs-replay parity checks (`M02`).
    pub atol: f32,
    /// Relative tolerance for element-wise eager-vs-replay parity checks (`M02`).
    pub rtol: f32,
    /// Require explicit CUDA graph parity audit telemetry in run measurements or machine logs.
    pub require_audit_evidence: bool,
    /// Require a new graph capture (`graph_captures` increment + distinct `GraphKey`) whenever
    /// geometry/shape changes across runs (`M03`).
    pub require_recapture_on_shape_change: bool,
}

impl GraphParityPolicy {
    /// Strict production policy enforced by `--verify-graph` in J3 and J5.
    pub const fn strict() -> Self {
        Self {
            min_replays: 1,
            atol: 1e-3,
            rtol: 1e-3,
            require_audit_evidence: true,
            require_recapture_on_shape_change: true,
        }
    }
}

impl Default for GraphParityPolicy {
    fn default() -> Self {
        Self::strict()
    }
}

/// Summary produced by [`validate_eager_vs_replay_parity`].
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ReplayParitySummary {
    pub checked_elements: usize,
    pub max_abs_diff: f32,
    pub max_rel_diff: f32,
}

/// Per-run CUDA graph shape / capture observation used by [`validate_graph_recapture_on_shape_change`].
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct GraphShapeRun {
    pub run_id: String,
    pub component: String,
    pub geometry: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graph_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replayed_geometry: Option<String>,
    pub captures: u64,
    pub replays: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cumulative_captures: Option<u64>,
}

/// Element-wise eager-vs-replay parity validator (`M02`).
///
/// Fails if slice lengths differ, either slice is empty, any element is non-finite, or ANY
/// single element exceeds `atol + rtol * |eager[i]|`.
pub fn validate_eager_vs_replay_parity(
    eager: &[f32],
    replay: &[f32],
    atol: f32,
    rtol: f32,
) -> Result<ReplayParitySummary, JourneyError> {
    if eager.is_empty() || replay.is_empty() {
        return Err(JourneyError::Assertion(
            "eager-vs-replay parity check refused empty output tensor".into(),
        ));
    }
    if eager.len() != replay.len() {
        return Err(JourneyError::Assertion(format!(
            "eager-vs-replay output length mismatch: eager={} elements vs replay={} elements",
            eager.len(),
            replay.len()
        )));
    }
    if !atol.is_finite() || atol < 0.0 || !rtol.is_finite() || rtol < 0.0 {
        return Err(JourneyError::Assertion(format!(
            "invalid parity tolerance: atol={atol}, rtol={rtol}"
        )));
    }

    let mut max_abs = 0.0_f32;
    let mut max_rel = 0.0_f32;
    for (idx, (&e, &r)) in eager.iter().zip(replay.iter()).enumerate() {
        if !e.is_finite() || !r.is_finite() {
            return Err(JourneyError::Assertion(format!(
                "replay_mismatch at element {idx}: non-finite value (eager={e}, replay={r})"
            )));
        }
        let abs_diff = (e - r).abs();
        let bound = atol + rtol * e.abs();
        let rel_diff = if e.abs() > 1e-12 {
            abs_diff / e.abs()
        } else {
            abs_diff
        };
        max_abs = max_abs.max(abs_diff);
        max_rel = max_rel.max(rel_diff);
        if abs_diff > bound {
            return Err(JourneyError::Assertion(format!(
                "replay_mismatch at element {idx}: eager={e:.6}, replay={r:.6}, abs_diff={abs_diff:.6} > tolerance={bound:.6} (atol={atol}, rtol={rtol})"
            )));
        }
    }

    Ok(ReplayParitySummary {
        checked_elements: eager.len(),
        max_abs_diff: max_abs,
        max_rel_diff: max_rel,
    })
}

/// Validate that every geometry/shape change triggers a new CUDA graph capture (`graph_captures`
/// increments) and never replays a previous geometry or collides `GraphKey` across shapes (`M03`).
pub fn validate_graph_recapture_on_shape_change(
    runs: &[GraphShapeRun],
) -> Result<(), JourneyError> {
    #[derive(Default)]
    struct ComponentState {
        seen_geometries: HashSet<String>,
        key_to_geometry: HashMap<String, String>,
        last_geometry: Option<String>,
        last_cumulative_captures: Option<u64>,
    }

    let mut per_component: BTreeMap<String, ComponentState> = BTreeMap::new();
    for run in runs {
        let state = per_component.entry(run.component.clone()).or_default();

        if let Some(replayed_geom) = run.replayed_geometry.as_deref()
            && replayed_geom != run.geometry
        {
            return Err(JourneyError::Assertion(format!(
                "CUDA graph geometry mismatch on run {} ({}): requested shape {:?} replayed stale geometry {:?}",
                run.run_id, run.component, run.geometry, replayed_geom
            )));
        }

        if let Some(gk) = run.graph_key.as_deref()
            && !gk.is_empty()
        {
            if let Some(prev_geom) = state.key_to_geometry.get(gk)
                && prev_geom != &run.geometry
            {
                return Err(JourneyError::Assertion(format!(
                    "CUDA graph GraphKey collision on run {} ({}): GraphKey {:?} reused after shape change {:?} -> {:?}",
                    run.run_id, run.component, gk, prev_geom, run.geometry
                )));
            }
            state
                .key_to_geometry
                .insert(gk.to_owned(), run.geometry.clone());
        }

        let is_new_geometry = !state.seen_geometries.contains(&run.geometry);
        if is_new_geometry && !state.seen_geometries.is_empty() {
            let prev = state.last_geometry.as_deref().unwrap_or("<previous>");
            let cum_incremented = match (state.last_cumulative_captures, run.cumulative_captures) {
                (Some(prev_c), Some(cur_c)) => cur_c > prev_c,
                _ => true,
            };
            if run.captures == 0 || !cum_incremented {
                return Err(JourneyError::Assertion(format!(
                    "CUDA graph recapture missing on run {} ({}): shape changed {:?} -> {:?} without incrementing graph_captures (run.captures={}, prev_cumulative={:?}, cur_cumulative={:?})",
                    run.run_id,
                    run.component,
                    prev,
                    run.geometry,
                    run.captures,
                    state.last_cumulative_captures,
                    run.cumulative_captures
                )));
            }
        }

        state.seen_geometries.insert(run.geometry.clone());
        state.last_geometry = Some(run.geometry.clone());
        if let Some(cum) = run.cumulative_captures {
            state.last_cumulative_captures = Some(cum);
        }
    }
    Ok(())
}

/// Pure validator for CUDA graph replay count (`M01`), eager-vs-replay parity (`M02`), and
/// shape-change recapture (`M03`) across real `cozy run show --full --json` payloads and machine logs.
pub fn validate_graph_parity_evidence(
    machine: &str,
    runs: &[(u64, Value)],
    logs_text: &str,
    policy: GraphParityPolicy,
) -> Result<Value, JourneyError> {
    if runs.is_empty() {
        return Err(JourneyError::Assertion(
            "--verify-graph requested, but no GPU run records were supplied to validate graph parity telemetry".into(),
        ));
    }

    let mut telemetry_hits: Vec<Value> = Vec::new();
    let mut mismatches: Vec<String> = Vec::new();
    let mut shape_runs: Vec<GraphShapeRun> = Vec::new();
    let mut total_captures = 0u64;
    let mut total_replays = 0u64;
    let mut saw_structured_graph_counters = false;

    for (run_num, full) in runs {
        let full_text = full.to_string();
        if full_text.contains("replay_mismatch") {
            mismatches.push(format!("run {run_num} reported replay_mismatch"));
        }

        let (run_captures, run_replays, saw_counters, obs_component, obs_graph_key) =
            extract_run_graph_counters(full);
        if saw_counters {
            saw_structured_graph_counters = true;
            total_captures = total_captures.saturating_add(run_captures);
            total_replays = total_replays.saturating_add(run_replays);
        }

        let mut audit_geometry: Option<String> = None;
        let mut audit_replayed_geometry: Option<String> = None;
        let mut audit_graph_key: Option<String> = obs_graph_key;
        let mut audit_component: Option<String> = obs_component;
        let mut audit_cum_captures: Option<u64> = None;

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
                    .or_else(|| audit.get("graph_replays"))
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                let bad = audit
                    .get("mismatches")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                let audit_atol = audit
                    .get("atol")
                    .or_else(|| audit.get("tolerance"))
                    .and_then(Value::as_f64)
                    .map_or(policy.atol, |v| v as f32);
                let audit_rtol = audit
                    .get("rtol")
                    .and_then(Value::as_f64)
                    .map_or(policy.rtol, |v| v as f32);

                if !saw_counters && checked > 0 {
                    total_replays = total_replays.saturating_add(checked);
                    saw_structured_graph_counters = true;
                }
                if let Some(c) = audit
                    .get("graph_captures")
                    .or_else(|| audit.get("captures"))
                    .and_then(Value::as_u64)
                    && !saw_counters
                {
                    total_captures = total_captures.saturating_add(c);
                }
                audit_cum_captures = audit
                    .get("cumulative_captures")
                    .or_else(|| audit.get("total_captures"))
                    .and_then(Value::as_u64);
                audit_geometry = audit
                    .get("geometry")
                    .or_else(|| audit.get("shape"))
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                audit_replayed_geometry = audit
                    .get("replayed_geometry")
                    .or_else(|| audit.get("captured_geometry"))
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                if audit_graph_key.is_none() {
                    audit_graph_key = audit
                        .get("graph_key")
                        .and_then(Value::as_str)
                        .map(str::to_owned);
                }
                if audit_component.is_none() {
                    audit_component = audit
                        .get("component")
                        .and_then(Value::as_str)
                        .map(str::to_owned);
                }

                // Element-wise eager vs replay parity check (M02).
                if let (Some(eager_arr), Some(replay_arr)) = (
                    audit.get("eager_output").and_then(Value::as_array),
                    audit.get("replay_output").and_then(Value::as_array),
                ) {
                    let eager: Vec<f32> = eager_arr
                        .iter()
                        .map(|v| v.as_f64().map_or(f32::NAN, |x| x as f32))
                        .collect();
                    let replay: Vec<f32> = replay_arr
                        .iter()
                        .map(|v| v.as_f64().map_or(f32::NAN, |x| x as f32))
                        .collect();
                    if let Err(err) =
                        validate_eager_vs_replay_parity(&eager, &replay, audit_atol, audit_rtol)
                    {
                        mismatches.push(format!("run {run_num}: {err}"));
                    }
                }

                if let Some(max_abs) = audit.get("max_abs_diff").and_then(Value::as_f64)
                    && (!max_abs.is_finite() || max_abs > f64::from(audit_atol))
                {
                    mismatches.push(format!(
                        "run {run_num} CUDA graph parity max_abs_diff={max_abs} exceeds tolerance {audit_atol}"
                    ));
                }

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

        let geometry = audit_geometry.or_else(|| extract_run_geometry(full));
        if let Some(geom) = geometry {
            let component = audit_component
                .or_else(|| {
                    full.pointer("/request/tool")
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                })
                .unwrap_or_else(|| "default".to_owned());
            let captures_for_shape = if saw_counters {
                run_captures
            } else {
                full.pointer("/measurements/cuda_graph_audit/graph_captures")
                    .or_else(|| full.pointer("/measurements/cuda_graph_audit/captures"))
                    .and_then(Value::as_u64)
                    .unwrap_or(0)
            };
            let replays_for_shape = if saw_counters {
                run_replays
            } else {
                full.pointer("/measurements/cuda_graph_audit/replays_audited")
                    .and_then(Value::as_u64)
                    .unwrap_or(0)
            };
            shape_runs.push(GraphShapeRun {
                run_id: run_num.to_string(),
                component,
                geometry: geom,
                graph_key: audit_graph_key,
                replayed_geometry: audit_replayed_geometry,
                captures: captures_for_shape,
                replays: replays_for_shape,
                cumulative_captures: audit_cum_captures,
            });
        }
    }

    let mut log_captures = 0u64;
    let mut log_replays = 0u64;
    for line in logs_text.lines() {
        let lower = line.to_ascii_lowercase();
        if let Some(v) = extract_u64_kv(&lower, "graph_captures=") {
            log_captures = log_captures.saturating_add(v);
        }
        if let Some(v) = extract_u64_kv(&lower, "graph_replays=") {
            log_replays = log_replays.saturating_add(v);
        }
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
    if !saw_structured_graph_counters {
        total_captures = log_captures;
        total_replays = log_replays;
    }

    if !mismatches.is_empty() {
        return Err(JourneyError::Assertion(format!(
            "--verify-graph detected CUDA graph replay mismatch(es) on {machine}: {}",
            mismatches.join("; ")
        )));
    }
    if policy.require_audit_evidence && telemetry_hits.is_empty() {
        let run_ids: Vec<u64> = runs.iter().map(|(id, _)| *id).collect();
        return Err(JourneyError::Assertion(format!(
            "--verify-graph was requested, but neither run telemetry (runs {run_ids:?}) nor machine logs on `{machine}` emitted CUDA graph parity audit verification evidence. Enable `dev = true` and `machine.cuda_graph_replay_audit = true` on `{machine}` with a runtime build that emits graph-parity verification telemetry, or omit `--verify-graph`."
        )));
    }
    if total_replays < policy.min_replays {
        let run_ids: Vec<u64> = runs.iter().map(|(id, _)| *id).collect();
        return Err(JourneyError::Assertion(format!(
            "CUDA graph replay verification failed on `{machine}` (runs {run_ids:?}): observed graph_replays={total_replays} < required minimum {} (graph replay disabled or bypassed)",
            policy.min_replays
        )));
    }
    if policy.require_recapture_on_shape_change && !shape_runs.is_empty() {
        validate_graph_recapture_on_shape_change(&shape_runs)?;
    }

    Ok(json!({
        "requested": true,
        "verified": true,
        "graph_captures": total_captures,
        "graph_replays": total_replays,
        "shape_runs_checked": shape_runs.len(),
        "evidence_count": telemetry_hits.len(),
        "evidence": telemetry_hits,
    }))
}

fn extract_run_graph_counters(full: &Value) -> (u64, u64, bool, Option<String>, Option<String>) {
    // 1. Prefer `measurements.residency.graphs` or `report.measured[].residency.graphs`.
    let mut captures = 0u64;
    let mut replays = 0u64;
    let mut saw = false;
    let mut component: Option<String> = None;
    let mut graph_key: Option<String> = None;

    if let Some(graphs) = full
        .pointer("/measurements/residency/graphs")
        .and_then(Value::as_object)
    {
        for (fam, entry) in graphs {
            if component.is_none() {
                component = Some(fam.clone());
            }
            if let Some(c) = entry.get("captures").and_then(Value::as_u64) {
                captures = captures.saturating_add(c);
                saw = true;
            }
            if let Some(r) = entry.get("replays").and_then(Value::as_u64) {
                replays = replays.saturating_add(r);
                saw = true;
            }
            if graph_key.is_none() {
                graph_key = entry
                    .get("graph_key")
                    .and_then(Value::as_str)
                    .map(str::to_owned);
            }
        }
    }
    if !saw
        && let Some(measured) = full.pointer("/report/measured").and_then(Value::as_array)
    {
        for item in measured {
            if let Some(graphs) = item.pointer("/residency/graphs").and_then(Value::as_object) {
                for (fam, entry) in graphs {
                    if component.is_none() {
                        component = Some(fam.clone());
                    }
                    if let Some(c) = entry.get("captures").and_then(Value::as_u64) {
                        captures = captures.saturating_add(c);
                        saw = true;
                    }
                    if let Some(r) = entry.get("replays").and_then(Value::as_u64) {
                        replays = replays.saturating_add(r);
                        saw = true;
                    }
                }
            }
        }
    }
    // 2. Fall back to `measurements.observations` `kernel.step_graph`.
    if !saw
        && let Some(obs) = full
            .pointer("/measurements/observations")
            .and_then(Value::as_array)
    {
        for row in obs {
            if row.get("name").and_then(Value::as_str) == Some("kernel.step_graph")
                && let Some(fields) = row.get("fields").and_then(Value::as_object)
            {
                if component.is_none() {
                    component = fields
                        .get("component")
                        .and_then(Value::as_str)
                        .map(str::to_owned);
                }
                if graph_key.is_none() {
                    graph_key = fields
                        .get("graph_key")
                        .and_then(Value::as_str)
                        .map(str::to_owned);
                }
                if let Some(c) = fields.get("captures").and_then(Value::as_u64) {
                    captures = captures.saturating_add(c);
                    saw = true;
                }
                if let Some(r) = fields.get("replays").and_then(Value::as_u64) {
                    replays = replays.saturating_add(r);
                    saw = true;
                }
            }
        }
    }
    (captures, replays, saw, component, graph_key)
}

fn extract_run_geometry(full: &Value) -> Option<String> {
    if let (Some(w), Some(h)) = (
        full.pointer("/request/input/width").and_then(Value::as_u64),
        full.pointer("/request/input/height").and_then(Value::as_u64),
    ) {
        return Some(format!("{w}x{h}"));
    }
    let ar = full
        .pointer("/request/input/aspect_ratio")
        .and_then(Value::as_str);
    let res = full
        .pointer("/request/input/resolution")
        .and_then(|v| v.as_str().map(str::to_owned).or_else(|| v.as_u64().map(|n| n.to_string())));
    let mp = full
        .pointer("/request/input/megapixels")
        .and_then(|v| v.as_f64().map(|n| format!("{n}mp")));
    match (ar, res.as_deref(), mp.as_deref()) {
        (Some(a), Some(r), _) => Some(format!("{a}@{r}")),
        (Some(a), None, Some(m)) => Some(format!("{a}@{m}")),
        (None, Some(r), _) => Some(r.to_owned()),
        _ => None,
    }
}

fn extract_u64_kv(line: &str, prefix: &str) -> Option<u64> {
    let idx = line.find(prefix)?;
    let digits: String = line[idx + prefix.len()..]
        .chars()
        .take_while(char::is_ascii_digit)
        .collect();
    digits.parse::<u64>().ok()
}

/// Inspect real runtime telemetry and machine logs for proof of CUDA graph parity verification.
///
/// Never claims `verified: true` merely because `--verify-graph` was passed: if `--verify-graph`
/// is requested against a build or machine that does not emit real CUDA graph parity audit
/// telemetry, emits `graph_replays == 0`, fails a shape-change recapture, or emits a
/// `replay_mismatch`, fails closed with an explicit actionable error.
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

    let mut runs = Vec::with_capacity(run_numbers.len());
    for &run_num in run_numbers {
        let run_str = run_num.to_string();
        let full = runner.run_json(
            &format!("inspect run {run_num} for CUDA graph parity telemetry"),
            &["run", "show", &run_str, "--full", "--json"],
            project_dir,
        )?;
        runs.push((run_num, full));
    }

    let logs = runner.run_raw(
        "inspect machine logs for CUDA graph parity audit",
        &["machine", "logs", machine, "--lines", "250"],
        project_dir,
    )?;
    let combined_logs = format!("{}\n{}", logs.stdout, logs.stderr);

    validate_graph_parity_evidence(machine, &runs, &combined_logs, GraphParityPolicy::strict())
}

/// Validate strict live `StepVerifier` plan-verification evidence across GPU runs (`--verify-plan`).
pub fn validate_plan_verification_evidence(machine: &str, runs: &[(u64, Value)], logs: &str) -> Result<Value, JourneyError> {
    if runs.is_empty() {
        return Err(JourneyError::Assertion("--verify-plan requested, but no GPU run records were supplied".into()));
    }
    let (mut missing_mismatches, mut missing_checked, mut total_mismatches, mut total_checked_steps, mut details) =
        (Vec::new(), Vec::new(), 0u64, 0u64, Vec::new());
    for (run_num, full) in runs {
        match full.pointer("/measurements/plan_verification_mismatches").and_then(Value::as_u64) {
            Some(0) => {}
            Some(n) => {
                total_mismatches = total_mismatches.saturating_add(n);
                details.push(format!("run {run_num}: plan_verification_mismatches={n}"));
            }
            None => missing_mismatches.push(*run_num),
        }
        match full.pointer("/measurements/plan_verification_checked_steps").and_then(Value::as_u64) {
            Some(0) => {
                details.push(format!("run {run_num}: plan_verification_checked_steps=0 (no steps verified)"));
            }
            Some(n) => {
                total_checked_steps = total_checked_steps.saturating_add(n);
            }
            None => missing_checked.push(*run_num),
        }
    }
    if logs.contains("StepVerifier observed plan drift") || logs.contains("step verification failed") {
        details.push(format!("machine `{machine}` logs reported StepVerifier drift/failure"));
    }
    if !details.is_empty() {
        return Err(JourneyError::Assertion(format!(
            "--verify-plan failed on `{machine}` (total_mismatches={total_mismatches}, total_checked_steps={total_checked_steps}): {}",
            details.join("; ")
        )));
    }
    if !missing_mismatches.is_empty() {
        return Err(JourneyError::Assertion(format!(
            "--verify-plan requested on `{machine}`, but runs {missing_mismatches:?} did not emit measurements.plan_verification_mismatches"
        )));
    }
    if !missing_checked.is_empty() {
        return Err(JourneyError::Assertion(format!(
            "--verify-plan requested on `{machine}`, but runs {missing_checked:?} did not emit measurements.plan_verification_checked_steps"
        )));
    }
    Ok(json!({ "requested": true, "verified": true, "runs_checked": runs.len(), "total_mismatches": 0, "total_checked_steps": total_checked_steps }))
}

/// Inspect real runtime telemetry and machine logs for strict `--verify-plan` evidence.
pub fn verify_plan_evidence(
    runner: &CozyRunner, project_dir: &Path, machine: &str, run_numbers: &[u64], requested: bool,
) -> Result<Value, JourneyError> {
    if !requested { return Ok(json!({ "requested": false, "verified": false })); }
    if run_numbers.is_empty() {
        return Err(JourneyError::Assertion("--verify-plan requested, but no GPU run IDs were recorded".into()));
    }
    let mut runs = Vec::with_capacity(run_numbers.len());
    for &run_num in run_numbers {
        let run_str = run_num.to_string();
        runs.push((run_num, runner.run_json(&format!("inspect run {run_num} for plan verification"), &["run", "show", &run_str, "--full", "--json"], project_dir)?));
    }
    let logs = runner.run_raw("inspect machine logs for StepVerifier drift", &["machine", "logs", machine, "--lines", "250"], project_dir)?;
    validate_plan_verification_evidence(machine, &runs, &format!("{}\n{}", logs.stdout, logs.stderr))
}

/// Observation of an asynchronous deduplicated weight fill (`RetainedAsyncFill` / `HostChunkPool`)
/// validated before downstream generation consumes the chunk (`M10`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AsyncDedupFillObservation {
    pub chunk_id: String,
    /// Expected immutable TensorFS content SHA-256 of the deduplicated chunk.
    pub expected_content_sha256: String,
    /// Observed SHA-256 of the filled buffer after fence completion (optional if `filled_bytes` supplied).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed_content_sha256: Option<String>,
    /// Optional raw filled payload bytes hashed directly via SHA-256 by the validator.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filled_bytes: Option<Vec<u8>>,
    /// Whether the async fill fence completed BEFORE downstream generation launched.
    pub fence_completed_before_launch: bool,
    /// Optional async copy / abort error surfaced by the fill session.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fill_error: Option<String>,
    /// Number of deduplicated consumers sharing this chunk (`>= 1`).
    pub dedup_consumers: u64,
    /// Whether downstream generation was allowed to start before fill verification settled.
    pub downstream_launched_before_fence: bool,
}

/// Validate async deduplicated fill fence & tensor/chunk SHA-256 parity BEFORE downstream
/// generation executes (`M10`).
pub fn validate_async_dedup_fill(obs: &AsyncDedupFillObservation) -> Result<(), JourneyError> {
    if obs.expected_content_sha256.trim().is_empty() {
        return Err(JourneyError::Assertion(format!(
            "async dedup fill `{}` missing expected_content_sha256",
            obs.chunk_id
        )));
    }
    if let Some(err) = obs.fill_error.as_deref().filter(|s| !s.trim().is_empty()) {
        return Err(JourneyError::Assertion(format!(
            "async dedup fill `{}` aborted with fill error before downstream generation: {err}",
            obs.chunk_id
        )));
    }
    if !obs.fence_completed_before_launch || obs.downstream_launched_before_fence {
        return Err(JourneyError::Assertion(format!(
            "async dedup fill `{}` fence violation before downstream generation (fence_completed_before_launch={}, downstream_launched_before_fence={})",
            obs.chunk_id, obs.fence_completed_before_launch, obs.downstream_launched_before_fence
        )));
    }
    if obs.dedup_consumers == 0 {
        return Err(JourneyError::Assertion(format!(
            "async dedup fill `{}` reported 0 consumers",
            obs.chunk_id
        )));
    }
    let computed_sha = obs
        .filled_bytes
        .as_deref()
        .map(|bytes| hex::encode(Sha256::digest(bytes)));
    let actual_sha = match (computed_sha.as_deref(), obs.observed_content_sha256.as_deref()) {
        (Some(c), Some(o)) => {
            if !c.eq_ignore_ascii_case(o) {
                return Err(JourneyError::Assertion(format!(
                    "async dedup fill `{}` payload digest mismatch: computed sha256={c} != reported observed_content_sha256={o}",
                    obs.chunk_id
                )));
            }
            c
        }
        (Some(c), None) => c,
        (None, Some(o)) => o,
        (None, None) => {
            return Err(JourneyError::Assertion(format!(
                "async dedup fill `{}` supplied neither filled_bytes nor observed_content_sha256",
                obs.chunk_id
            )));
        }
    };
    if !actual_sha.eq_ignore_ascii_case(obs.expected_content_sha256.trim()) {
        return Err(JourneyError::Assertion(format!(
            "corrupted async deduplicated fill `{}` detected before downstream generation: actual sha256={actual_sha} != expected sha256={}",
            obs.chunk_id, obs.expected_content_sha256
        )));
    }
    Ok(())
}

/// Inspect a real `cozy run show --full --json` record for any `async_fill` / `kernel.varena`
/// fill-integrity observations and validate them via [`validate_async_dedup_fill`] (`M10`).
pub fn validate_run_varena_fills(run_full: &Value, run_ref: &str) -> Result<(), JourneyError> {
    if let Some(fills) = run_full
        .pointer("/measurements/async_fills")
        .and_then(Value::as_array)
    {
        for raw in fills {
            let obs: AsyncDedupFillObservation =
                serde_json::from_value(raw.clone()).map_err(|e| {
                    JourneyError::Assertion(format!(
                        "run {run_ref} malformed measurements.async_fills entry: {e}"
                    ))
                })?;
            validate_async_dedup_fill(&obs)?;
        }
    }
    if let Some(obs_list) = run_full
        .pointer("/measurements/observations")
        .and_then(Value::as_array)
    {
        for row in obs_list {
            if row.get("name").and_then(Value::as_str) == Some("kernel.varena")
                && let Some(fields) = row.get("fields").and_then(Value::as_object)
            {
                let corrupt = fields
                    .get("corrupt_fills")
                    .or_else(|| fields.get("fill_errors"))
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                if corrupt > 0 {
                    return Err(JourneyError::Assertion(format!(
                        "run {run_ref} kernel.varena reported {corrupt} corrupted/failed async fill(s): {row}"
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Observation of a durable `--action-id` render surviving restart/retry idempotency (`M14`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DurableRenderObservation {
    pub action_id: String,
    pub node_name: String,
    /// Distinct run IDs observed across initial submit and post-restart retry/reconcile for `action_id`.
    pub resolved_run_ids: Vec<String>,
    /// Final settled status of the durable render run.
    pub final_run_status: String,
    /// Real `cozy get <node> --full --json` (or `cozy get --all --full --json`) document inspected
    /// after settlement.
    pub board_nodes_doc: Value,
    /// Take numbers that existed on `node_name` BEFORE this render action was accepted.
    #[serde(default)]
    pub baseline_take_numbers: Vec<u64>,
}

/// Extract the `takes` array for `node_name` from a real `cozy get ... --full --json` document.
pub fn extract_node_takes_from_get_doc(doc: &Value, node_name: &str) -> Result<Vec<Value>, JourneyError> {
    let node = doc
        .get("nodes")
        .and_then(|n| n.get(node_name))
        .ok_or_else(|| {
            JourneyError::Assertion(format!(
                "missing node `{node_name}` in cozy get --full --json output"
            ))
        })?;
    Ok(node
        .get("takes")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default())
}

/// Assert durable render-action idempotency across restart/retry (`M14`):
/// exactly 1 logical run ID, terminal `completed` status, and **exactly 1 new take** produced
/// with zero duplicates.
pub fn validate_durable_render_idempotency(
    obs: &DurableRenderObservation,
) -> Result<(), JourneyError> {
    if obs.action_id.trim().is_empty() {
        return Err(JourneyError::Assertion(
            "durable render idempotency check requires a non-empty action_id".into(),
        ));
    }
    let unique_runs: HashSet<&str> = obs
        .resolved_run_ids
        .iter()
        .map(String::as_str)
        .filter(|s| !s.is_empty())
        .collect();
    if unique_runs.is_empty() {
        return Err(JourneyError::Assertion(format!(
            "durable render action `{}` resolved to 0 run IDs after restart",
            obs.action_id
        )));
    }
    if unique_runs.len() != 1 {
        return Err(JourneyError::Assertion(format!(
            "durable render action `{}` violated idempotency after restart: produced {} distinct run IDs ({:?}, expected exactly 1)",
            obs.action_id,
            unique_runs.len(),
            obs.resolved_run_ids
        )));
    }
    if obs.final_run_status != "completed" && obs.final_run_status != "succeeded" {
        return Err(JourneyError::Assertion(format!(
            "durable render action `{}` did not settle cleanly after restart (status={:?})",
            obs.action_id, obs.final_run_status
        )));
    }

    let baseline: HashSet<u64> = obs.baseline_take_numbers.iter().copied().collect();
    let takes = extract_node_takes_from_get_doc(&obs.board_nodes_doc, &obs.node_name)?;
    let new_takes: Vec<&Value> = takes
        .iter()
        .filter(|t| {
            let num = t.get("number").and_then(Value::as_u64);
            !num.is_some_and(|n| baseline.contains(&n))
        })
        .collect();

    if new_takes.len() != 1 {
        return Err(JourneyError::Assertion(format!(
            "durable render action `{}` on node `{}` violated take idempotency after restart: expected exactly 1 take, found {} take(s) (baseline={:?})",
            obs.action_id,
            obs.node_name,
            new_takes.len(),
            obs.baseline_take_numbers
        )));
    }
    let sha = new_takes[0]
        .get("sha256")
        .and_then(Value::as_str)
        .unwrap_or_default();
    if sha.trim().is_empty() {
        return Err(JourneyError::Assertion(format!(
            "durable render action `{}` produced a take without a content sha256: {}",
            obs.action_id, new_takes[0]
        )));
    }
    Ok(())
}

/// Observation of a cancellation racing with output publication (`M15`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CancelPublicationObservation {
    pub node_name: String,
    pub canceled_run_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub canceled_run_number: Option<u64>,
    pub final_run_status: String,
    /// Real `cozy get <node> --full --json` (or `cozy get --all --full --json`) document inspected
    /// after cancellation settled.
    pub board_nodes_doc: Value,
    /// Take numbers that existed on `node_name` BEFORE the cancelled render was submitted.
    #[serde(default)]
    pub baseline_take_numbers: Vec<u64>,
}

/// Assert zero cancelled takes appear in the project/board after cancelling during output
/// publication (`M15`).
pub fn validate_cancel_publication_race(
    obs: &CancelPublicationObservation,
) -> Result<(), JourneyError> {
    if obs.final_run_status != "canceled" && obs.final_run_status != "cancelled" {
        return Err(JourneyError::Assertion(format!(
            "cancel-during-publication race failed on run `{}`: expected terminal status \"canceled\", observed {:?}",
            obs.canceled_run_id, obs.final_run_status
        )));
    }

    let baseline: HashSet<u64> = obs.baseline_take_numbers.iter().copied().collect();
    let takes = extract_node_takes_from_get_doc(&obs.board_nodes_doc, &obs.node_name)?;
    for take in &takes {
        let take_num = take.get("number").and_then(Value::as_u64);
        let take_run_num = take.get("run").and_then(Value::as_u64);
        let take_run_id = take.get("run_id").and_then(Value::as_str);
        let take_state = take.get("state").and_then(Value::as_str).unwrap_or_default();

        if take_state == "canceled" || take_state == "cancelled" {
            return Err(JourneyError::Assertion(format!(
                "cancel-during-publication leaked cancelled take {:?} onto board node `{}`: {take}",
                take_num, obs.node_name
            )));
        }
        if take_run_id == Some(obs.canceled_run_id.as_str()) {
            return Err(JourneyError::Assertion(format!(
                "cancel-during-publication leaked take {:?} for cancelled run_id `{}` onto board node `{}`",
                take_num, obs.canceled_run_id, obs.node_name
            )));
        }
        if let (Some(c_num), Some(t_num)) = (obs.canceled_run_number, take_run_num)
            && c_num == t_num
        {
            return Err(JourneyError::Assertion(format!(
                "cancel-during-publication leaked take {:?} for cancelled run #{c_num} onto board node `{}`",
                take_num, obs.node_name
            )));
        }
        if let Some(n) = take_num
            && !baseline.contains(&n)
        {
            return Err(JourneyError::Assertion(format!(
                "cancel-during-publication published unexpected new take #{n} onto board node `{}` after cancellation (baseline={:?})",
                obs.node_name, obs.baseline_take_numbers
            )));
        }
    }
    Ok(())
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

/// One compiled-in kernel sidecar pin parsed from `--print-kernel-pins` JSON.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelPinDigest {
    pub os: String,
    pub arch: String,
    pub sm: String,
    pub sha256: String,
}

/// Kernel pin / ABI probe output parsed from `cozy __cozy_runtime --print-kernel-pins` or `--sidecar-abi-version`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KernelPinsProbe {
    pub schema_hash: Option<String>,
    pub input_hash: Option<String>,
    pub abi_version: Option<u32>,
    pub strict: bool,
    pub pins: Vec<KernelPinDigest>,
}

/// Expected candidate identity probed from the local candidate binary/sidecar and git metadata.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExpectedCandidateIdentity {
    pub engine_version: Option<String>,
    pub git_sha: Option<String>,
    pub engine_binary_sha256: Option<String>,
    pub sidecar_sha256: Option<String>,
    pub sidecar_schema_hash: Option<String>,
    pub sidecar_abi_version: Option<u32>,
    pub kernel_pins_strict: bool,
    pub kernel_pins: Vec<KernelPinDigest>,
}

/// Observed pod identity parsed from `cozy machine show --json`, `machine update --json`, logs, and SSH probe.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ObservedPodIdentity {
    pub pod_name: String,
    pub state: String,
    pub engine_version: Option<String>,
    pub git_sha: Option<String>,
    pub engine_sha256: Option<String>,
    pub executor_sha256: Option<String>,
    pub strassen_sha256: Option<String>,
    pub sidecar_sha256: Option<String>,
    pub sidecar_schema_hash: Option<String>,
    pub sidecar_abi_version: Option<u32>,
    pub platform: Option<String>,
    pub gpu_sm: Option<String>,
}

/// Verified pod candidate identity recorded directly into `receipt.json` (`xs-277`).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct PodCandidateVerification {
    pub pod_name: String,
    pub verified: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub engine_version: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub git_sha: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub engine_sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub executor_sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strassen_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sidecar_sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sidecar_schema_hash: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sidecar_abi_version: Option<u32>,
}

/// Parse `<cozy> --version` stdout (e.g. `"cozy 0.29.0-dev+g5dc496dd\n"`) into the version string.
pub fn parse_cozy_version_output(stdout: &str) -> Option<String> {
    let line = stdout.lines().find(|l| !l.trim().is_empty())?.trim();
    let ver = line.strip_prefix("cozy ").unwrap_or(line).trim();
    (!ver.is_empty()).then(|| ver.to_owned())
}

/// Parse `--print-kernel-pins` (JSON or `key=value`) or bare `--sidecar-abi-version` integer output.
pub fn parse_kernel_pins_output(stdout: &str) -> KernelPinsProbe {
    let trimmed = stdout.trim();
    if trimmed.is_empty() {
        return KernelPinsProbe::default();
    }
    if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
        if val.is_object() {
            let schema_hash = val
                .get("sidecar_schema_hash")
                .or_else(|| val.get("kernel_schema_hash"))
                .or_else(|| val.get("schema_hash"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            let input_hash = val
                .get("kernel_input_hash")
                .or_else(|| val.get("input_hash"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            let abi_version = val
                .get("abi_version")
                .or_else(|| val.get("sidecar_abi_version"))
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok());
            let strict = val.get("strict").and_then(Value::as_bool).unwrap_or(false);
            let pins = val
                .get("pins")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|p| {
                            let get = |k| p.get(k)?.as_str().map(|s| s.trim().to_ascii_lowercase());
                            let (os, arch, sm, sha256) = (get("os")?, get("arch")?, get("sm")?, get("sha256")?);
                            (!os.is_empty() && !arch.is_empty() && !sm.is_empty() && sha256.len() == 64)
                                .then_some(KernelPinDigest { os, arch, sm, sha256 })
                        })
                        .collect()
                })
                .unwrap_or_default();
            return KernelPinsProbe { schema_hash, input_hash, abi_version, strict, pins };
        }
        if let Some(v) = val.as_u64().and_then(|n| u32::try_from(n).ok()) {
            return KernelPinsProbe {
                abi_version: Some(v),
                ..KernelPinsProbe::default()
            };
        }
    }
    if let Ok(v) = trimmed.parse::<u32>() {
        return KernelPinsProbe {
            abi_version: Some(v),
            ..KernelPinsProbe::default()
        };
    }
    let mut probe = KernelPinsProbe::default();
    for line in trimmed.lines() {
        if let Some((k, v)) = line.split_once('=') {
            let key = k.trim();
            let val = v.trim().trim_matches('"');
            if val.is_empty() {
                continue;
            }
            match key {
                "sidecar_schema_hash" | "kernel_schema_hash" | "schema_hash" | "SIDECAR_SCHEMA_HASH" => {
                    probe.schema_hash = Some(val.to_owned());
                }
                "kernel_input_hash" | "input_hash" | "KERNEL_INPUT_HASH" => {
                    probe.input_hash = Some(val.to_owned());
                }
                "abi_version" | "sidecar_abi_version" | "SIDECAR_ABI_VERSION" => {
                    probe.abi_version = val.parse::<u32>().ok();
                }
                _ => {}
            }
        }
    }
    probe
}

/// Probe a local `cozy` executable for `SIDECAR_SCHEMA_HASH`, `KERNEL_INPUT_HASH`, and `SIDECAR_ABI_VERSION`.
pub fn probe_executable_kernel_pins(cozy_bin: &Path) -> KernelPinsProbe {
    let mut probe = Command::new(cozy_bin)
        .args(["__cozy_runtime", "--print-kernel-pins"])
        .env_remove("COZY_HOME")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| parse_kernel_pins_output(&String::from_utf8_lossy(&o.stdout)))
        .unwrap_or_default();
    if probe.abi_version.is_none()
        && let Ok(out) = Command::new(cozy_bin)
            .args(["__cozy_runtime", "--sidecar-abi-version"])
            .env_remove("COZY_HOME")
            .output()
        && out.status.success()
    {
        let fallback = parse_kernel_pins_output(&String::from_utf8_lossy(&out.stdout));
        probe.abi_version = fallback.abi_version;
        if probe.schema_hash.is_none() {
            probe.schema_hash = fallback.schema_hash;
        }
    }
    probe
}

/// Probe expected candidate identity from the local candidate `cozy` binary / sidecar and git metadata.
pub fn probe_local_candidate_identity(
    cozy_bin: &Path,
    candidate_engine: Option<&str>,
    candidate_sidecar: Option<&str>,
    git_sha: Option<&str>,
    explicit_schema_hash: Option<&str>,
) -> ExpectedCandidateIdentity {
    let engine_path: Option<PathBuf> = candidate_engine
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .or_else(|| cozy_bin.is_file().then(|| cozy_bin.to_path_buf()));

    let engine_binary_sha256 = engine_path
        .as_deref()
        .and_then(|p| std::fs::read(p).ok())
        .map(|bytes| hex::encode(Sha256::digest(&bytes)));

    let sidecar_sha256 = candidate_sidecar
        .map(Path::new)
        .filter(|p| p.is_file())
        .and_then(|p| std::fs::read(p).ok())
        .map(|bytes| hex::encode(Sha256::digest(&bytes)));

    let version_bin = engine_path.as_deref().unwrap_or(cozy_bin);
    let engine_version = Command::new(version_bin)
        .arg("--version")
        .env_remove("COZY_HOME")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| parse_cozy_version_output(&String::from_utf8_lossy(&o.stdout)));

    let pins = probe_executable_kernel_pins(version_bin);
    let sidecar_schema_hash = explicit_schema_hash
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or(pins.schema_hash);

    let normalized_git_sha = git_sha
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("unknown"))
        .map(str::to_owned)
        .or_else(|| {
            std::env::var("GITHUB_SHA")
                .ok()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
        })
        .or_else(|| {
            Command::new("git")
                .args(["rev-parse", "HEAD"])
                .output()
                .ok()
                .filter(|o| o.status.success())
                .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
                .filter(|s| !s.is_empty())
        });

    ExpectedCandidateIdentity {
        engine_version,
        git_sha: normalized_git_sha,
        engine_binary_sha256,
        sidecar_sha256,
        sidecar_schema_hash,
        sidecar_abi_version: pins.abi_version,
        kernel_pins_strict: pins.strict,
        kernel_pins: pins.pins,
    }
}

/// Extract a reported `SIDECAR_SCHEMA_HASH` token from machine startup/worker logs if present.
pub fn extract_schema_hash_from_logs(logs: &str) -> Option<String> {
    for line in logs.lines().rev() {
        for key in [
            "sidecar_schema_hash=",
            "kernel_schema_hash=",
            "SIDECAR_SCHEMA_HASH=",
            "\"sidecar_schema_hash\":",
            "\"kernel_schema_hash\":",
            "\"schema_hash\":",
        ] {
            if let Some(idx) = line.find(key) {
                let rest = line[idx + key.len()..].trim_start();
                let cleaned = rest.trim_start_matches('"');
                let token: String = cleaned
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
                    .collect();
                if !token.is_empty() {
                    return Some(token);
                }
            }
        }
    }
    None
}

fn normalize_gpu_sm_family(raw: &str) -> String {
    let trimmed = raw.trim().to_ascii_lowercase();
    if trimmed.starts_with("apple") {
        return "apple".to_owned();
    }
    if let Some(rest) = trimmed.strip_prefix("sm") {
        let rest = rest.strip_prefix('_').unwrap_or(rest);
        let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        if !digits.is_empty() {
            return format!("sm{digits}");
        }
    }
    trimmed
}

/// Parse observed pod identity from `cozy machine show --json`, optional `machine update --json`,
/// optional machine logs, and optional SSH probe stdout.
pub fn parse_pod_identity(
    pod_name: &str,
    shown: &Value,
    update_doc: Option<&Value>,
    logs_text: Option<&str>,
    ssh_probe_stdout: Option<&str>,
) -> ObservedPodIdentity {
    let str_ptr = |val: &Value, ptrs: &[&str]| -> Option<String> {
        for ptr in ptrs {
            if let Some(s) = val
                .pointer(ptr)
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                return Some(s.to_owned());
            }
        }
        None
    };

    let state = shown
        .get("state")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let engine_version = str_ptr(shown, &["/status/version", "/status/node/version"]).or_else(|| {
        update_doc.and_then(|d| str_ptr(d, &["/engine", "/to/cozy"]))
    });
    let git_sha = str_ptr(shown, &["/status/commit", "/status/node/commit"]);
    let engine_sha256 = str_ptr(
        shown,
        &["/status/engine_sha256", "/status/node/engine_sha256"],
    )
    .or_else(|| update_doc.and_then(|d| str_ptr(d, &["/engine_sha256", "/to/engine_sha256"])));
    let executor_sha256 = str_ptr(
        shown,
        &["/status/executor_sha256", "/status/node/executor_sha256"],
    )
    .or_else(|| update_doc.and_then(|d| str_ptr(d, &["/executor_sha256", "/to/executor_sha256"])));
    let strassen_sha256 = str_ptr(
        shown,
        &["/status/strassen_sha256", "/status/node/strassen_sha256"],
    )
    .or_else(|| update_doc.and_then(|d| str_ptr(d, &["/strassen_sha256", "/to/strassen_sha256"])));
    let sidecar_sha256 = str_ptr(
        shown,
        &["/status/sidecar_sha256", "/status/node/sidecar_sha256"],
    )
    .or_else(|| update_doc.and_then(|d| str_ptr(d, &["/sidecar_sha256", "/to/sidecar_sha256"])));
    let platform = str_ptr(shown, &["/status/platform", "/status/node/platform"]);
    let gpu_sm = str_ptr(shown, &["/status/gpus/0/family", "/status/node/gpus/0/family"])
        .map(|fam| normalize_gpu_sm_family(&fam));

    let ssh_pins = ssh_probe_stdout
        .map(parse_kernel_pins_output)
        .unwrap_or_default();

    let sidecar_schema_hash = str_ptr(
        shown,
        &[
            "/status/sidecar_schema_hash",
            "/status/kernel_schema_hash",
            "/status/schema_hash",
            "/status/node/sidecar_schema_hash",
            "/status/node/kernel_schema_hash",
        ],
    )
    .or_else(|| {
        update_doc.and_then(|d| {
            str_ptr(
                d,
                &[
                    "/sidecar_schema_hash",
                    "/kernel_schema_hash",
                    "/schema_hash",
                    "/to/sidecar_schema_hash",
                    "/to/schema_hash",
                ],
            )
        })
    })
    .or(ssh_pins.schema_hash)
    .or_else(|| logs_text.and_then(extract_schema_hash_from_logs));

    let sidecar_abi_version = shown
        .pointer("/status/sidecar_abi_version")
        .or_else(|| shown.pointer("/status/abi_version"))
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .or(ssh_pins.abi_version);

    ObservedPodIdentity {
        pod_name: pod_name.to_owned(),
        state,
        engine_version,
        git_sha,
        engine_sha256,
        executor_sha256,
        strassen_sha256,
        sidecar_sha256,
        sidecar_schema_hash,
        sidecar_abi_version,
        platform,
        gpu_sm,
    }
}

/// True if two git SHAs match exactly (case-insensitive) or one is a valid >=7-char hex prefix of the other.
pub fn git_sha_matches(expected: &str, observed: &str) -> bool {
    let a = expected.trim().to_ascii_lowercase();
    let b = observed.trim().to_ascii_lowercase();
    if a.is_empty() || b.is_empty() {
        return false;
    }
    if a == b {
        return true;
    }
    let min_len = a.len().min(b.len());
    min_len >= 7
        && a.bytes().all(|c| c.is_ascii_hexdigit())
        && b.bytes().all(|c| c.is_ascii_hexdigit())
        && (a.starts_with(&b) || b.starts_with(&a))
}

/// Verify fail-closed that a rented pod reports the exact candidate `engine_version`, git SHA,
/// binary SHA-256 (when reported), and `SIDECAR_SCHEMA_HASH` (`xs-277`).
pub fn verify_pod_candidate_identity(
    expected: &ExpectedCandidateIdentity,
    observed: &ObservedPodIdentity,
) -> Result<PodCandidateVerification, JourneyError> {
    if observed.state != "ready" {
        return Err(JourneyError::Assertion(format!(
            "candidate verification failed on pod `{}`: expected state=\"ready\", observed {:?}",
            observed.pod_name, observed.state
        )));
    }

    if let Some(exp_ver) = expected.engine_version.as_deref() {
        match observed.engine_version.as_deref() {
            Some(got) if got == exp_ver => {}
            Some(got) => {
                return Err(JourneyError::Assertion(format!(
                    "candidate verification failed on pod `{}`: engine_version mismatch (expected {exp_ver:?}, pod reported {got:?})",
                    observed.pod_name
                )));
            }
            None => {
                return Err(JourneyError::Assertion(format!(
                    "candidate verification failed on pod `{}`: pod omitted status.version (expected {exp_ver:?})",
                    observed.pod_name
                )));
            }
        }
    }

    if let Some(exp_sha) = expected.git_sha.as_deref() {
        match observed.git_sha.as_deref() {
            Some(got) if git_sha_matches(exp_sha, got) => {}
            Some(got) => {
                return Err(JourneyError::Assertion(format!(
                    "candidate verification failed on pod `{}`: git SHA mismatch (expected {exp_sha:?}, pod reported {got:?})",
                    observed.pod_name
                )));
            }
            None => {
                return Err(JourneyError::Assertion(format!(
                    "candidate verification failed on pod `{}`: pod omitted status.commit (expected git SHA {exp_sha:?})",
                    observed.pod_name
                )));
            }
        }
    }

    if let (Some(exp_bin_sha), Some(got_bin_sha)) = (
        expected.engine_binary_sha256.as_deref(),
        observed.engine_sha256.as_deref(),
    ) && !exp_bin_sha.eq_ignore_ascii_case(got_bin_sha)
    {
        return Err(JourneyError::Assertion(format!(
            "candidate verification failed on pod `{}`: engine_sha256 mismatch (expected {exp_bin_sha}, pod reported {got_bin_sha})",
            observed.pod_name
        )));
    }

    let expected_pin_sha: Option<&str> = if let Some(explicit) = expected.sidecar_sha256.as_deref() {
        Some(explicit)
    } else if expected.kernel_pins_strict {
        let Some(sm) = observed.gpu_sm.as_deref().map(str::to_ascii_lowercase) else {
            return Err(JourneyError::Assertion(format!(
                "candidate verification failed on pod `{}`: pod omitted status.gpus[0].family (required to verify strict KERNEL_PINS)",
                observed.pod_name
            )));
        };
        let (pod_os, pod_arch) = observed
            .platform
            .as_deref()
            .and_then(|p| p.split_once('/'))
            .map(|(o, a)| (o.trim().to_ascii_lowercase(), a.trim().to_ascii_lowercase()))
            .unwrap_or_else(|| ("linux".to_owned(), "x86_64".to_owned()));
        let pin = expected.kernel_pins.iter().find(|p| p.os == pod_os && p.arch == pod_arch && p.sm == sm);
        let Some(p) = pin else {
            return Err(JourneyError::Assertion(format!(
                "candidate verification failed on pod `{}`: strict KERNEL_PINS has no pin for ({pod_os}/{pod_arch}, {sm})",
                observed.pod_name
            )));
        };
        Some(p.sha256.as_str())
    } else {
        None
    };

    if let Some(exp_sha) = expected_pin_sha {
        match observed.sidecar_sha256.as_deref().or(observed.strassen_sha256.as_deref()) {
            Some(got) if got.eq_ignore_ascii_case(exp_sha) => {}
            Some(got) => {
                return Err(JourneyError::Assertion(format!(
                    "candidate verification failed on pod `{}`: sidecar_sha256 mismatch (expected {exp_sha}, pod reported {got})",
                    observed.pod_name
                )));
            }
            None => {
                return Err(JourneyError::Assertion(format!(
                    "candidate verification failed on pod `{}`: pod did not report status.sidecar_sha256 (expected {exp_sha})",
                    observed.pod_name
                )));
            }
        }
    }

    if let Some(exp_schema) = expected.sidecar_schema_hash.as_deref() {
        match observed.sidecar_schema_hash.as_deref() {
            Some(got) if got.eq_ignore_ascii_case(exp_schema) => {}
            Some(got) => {
                return Err(JourneyError::Assertion(format!(
                    "candidate verification failed on pod `{}`: SIDECAR_SCHEMA_HASH mismatch (expected {exp_schema:?}, pod reported {got:?})",
                    observed.pod_name
                )));
            }
            None => {
                return Err(JourneyError::Assertion(format!(
                    "candidate verification failed on pod `{}`: pod did not report SIDECAR_SCHEMA_HASH (expected {exp_schema:?})",
                    observed.pod_name
                )));
            }
        }
    }

    if let (Some(exp_abi), Some(got_abi)) = (expected.sidecar_abi_version, observed.sidecar_abi_version)
        && exp_abi != got_abi
    {
        return Err(JourneyError::Assertion(format!(
            "candidate verification failed on pod `{}`: SIDECAR_ABI_VERSION mismatch (expected v{exp_abi}, pod reported v{got_abi})",
            observed.pod_name
        )));
    }

    Ok(PodCandidateVerification {
        pod_name: observed.pod_name.clone(),
        verified: true,
        engine_version: observed.engine_version.clone(),
        git_sha: observed.git_sha.clone(),
        engine_sha256: observed.engine_sha256.clone(),
        executor_sha256: observed.executor_sha256.clone(),
        strassen_sha256: observed.strassen_sha256.clone(),
        sidecar_sha256: observed
            .sidecar_sha256
            .clone()
            .or_else(|| observed.strassen_sha256.clone()),
        sidecar_schema_hash: observed.sidecar_schema_hash.clone(),
        sidecar_abi_version: observed.sidecar_abi_version,
    })
}

/// Install the built candidate engine and/or Strassen sidecar on the target pod via
/// `cozy machine update <pod> --engine <cand> [--strassen <sidecar>]`, then assert the pod
/// reports the exact candidate `engine_version`, git SHA, binary digest, and `SIDECAR_SCHEMA_HASH`.
pub fn install_and_verify_candidate_on_pod(
    config: &HarnessConfig,
    runner: &CozyRunner,
) -> Result<Option<PodCandidateVerification>, JourneyError> {
    if config.candidate_engine.is_none() && config.candidate_sidecar.is_none() {
        return Ok(None);
    }
    let pod = config
        .machine
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            JourneyError::Assertion(
                "--candidate-engine / --candidate-sidecar requires --on <machine>".into(),
            )
        })?;
    let cwd = std::env::temp_dir();

    let expected = probe_local_candidate_identity(
        &config.cozy_bin,
        config.candidate_engine.as_deref(),
        config.candidate_sidecar.as_deref(),
        config.git_sha.as_deref(),
        config.expected_schema_hash.as_deref(),
    );

    let mut update_args: Vec<String> = vec!["machine".into(), "update".into(), pod.to_owned()];
    if let Some(eng) = &config.candidate_engine {
        update_args.push("--engine".into());
        update_args.push(eng.clone());
    }
    if let Some(sidecar) = &config.candidate_sidecar {
        update_args.push("--strassen".into());
        update_args.push(sidecar.clone());
    }
    update_args.push("--json".into());
    let arg_refs: Vec<&str> = update_args.iter().map(String::as_str).collect();
    let update_rec = runner.run_ok("install candidate on pod via machine update", &arg_refs, &cwd)?;
    let update_doc = parse_last_json(&update_rec.stdout).ok();

    let shown = runner.run_json(
        "inspect pod status after candidate install",
        &["machine", "show", pod, "--json"],
        &cwd,
    )?;

    // Read runtime sidecar identity strictly from `cozy machine show --json` (and optional logs);
    // never fall back to SSH'ing `--print-kernel-pins`, which only prints the binary's compiled-in
    // constant instead of the actual on-disk/loaded sidecar (`cl-1446`).
    let mut logs_text = None;
    let needs_schema_probe = shown.pointer("/status/sidecar_schema_hash").is_none()
        && shown.pointer("/status/kernel_schema_hash").is_none()
        && shown.pointer("/status/schema_hash").is_none();

    if needs_schema_probe
        && let Ok(logs) = runner.run_raw(
            "inspect pod logs for SIDECAR_SCHEMA_HASH",
            &["machine", "logs", pod, "--lines", "250"],
            &cwd,
        )
    {
        logs_text = Some(format!("{}\n{}", logs.stdout, logs.stderr));
    }

    let observed = parse_pod_identity(
        pod,
        &shown,
        update_doc.as_ref(),
        logs_text.as_deref(),
        None,
    );
    let verified = verify_pod_candidate_identity(&expected, &observed)?;
    Ok(Some(verified))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_expected() -> ExpectedCandidateIdentity {
        ExpectedCandidateIdentity {
            engine_version: Some("0.29.0-dev+g5dc496dd".into()),
            git_sha: Some("5dc496dd06abcdef1234567890abcdef12345678".into()),
            engine_binary_sha256: Some("a".repeat(64)),
            sidecar_sha256: Some("b".repeat(64)),
            sidecar_schema_hash: Some("0123456789abcdef".into()),
            sidecar_abi_version: Some(2),
            kernel_pins_strict: false,
            kernel_pins: Vec::new(),
        }
    }

    fn sample_observed() -> ObservedPodIdentity {
        ObservedPodIdentity {
            pod_name: "pod-blackwell-1".into(),
            state: "ready".into(),
            engine_version: Some("0.29.0-dev+g5dc496dd".into()),
            git_sha: Some("5dc496dd06abcdef1234567890abcdef12345678".into()),
            engine_sha256: Some("a".repeat(64)),
            executor_sha256: Some("a".repeat(64)),
            strassen_sha256: Some("b".repeat(64)),
            sidecar_sha256: Some("b".repeat(64)),
            sidecar_schema_hash: Some("0123456789abcdef".into()),
            sidecar_abi_version: Some(2),
            platform: Some("linux/x86_64".into()),
            gpu_sm: Some("sm120".into()),
        }
    }

    #[test]
    fn verify_pod_candidate_identity_accepts_exact_match_and_short_sha_prefix() {
        let exp = sample_expected();
        let mut obs = sample_observed();
        let verified = verify_pod_candidate_identity(&exp, &obs).unwrap();
        assert!(verified.verified);
        assert_eq!(verified.engine_version.as_deref(), Some("0.29.0-dev+g5dc496dd"));
        assert_eq!(verified.sidecar_schema_hash.as_deref(), Some("0123456789abcdef"));

        // Short 8-hex git SHA reported by pod still matches full 40-hex expected SHA.
        obs.git_sha = Some("5dc496dd".into());
        assert!(verify_pod_candidate_identity(&exp, &obs).is_ok());
    }

    #[test]
    fn verify_pod_candidate_identity_fails_closed_on_version_sha_or_schema_mismatch() {
        let exp = sample_expected();

        let mut wrong_ver = sample_observed();
        wrong_ver.engine_version = Some("0.28.0".into());
        assert!(verify_pod_candidate_identity(&exp, &wrong_ver).is_err());

        let mut wrong_git = sample_observed();
        wrong_git.git_sha = Some("deadbeef00000000000000000000000000000000".into());
        assert!(verify_pod_candidate_identity(&exp, &wrong_git).is_err());

        let mut wrong_bin = sample_observed();
        wrong_bin.engine_sha256 = Some("c".repeat(64));
        assert!(verify_pod_candidate_identity(&exp, &wrong_bin).is_err());

        let mut wrong_schema = sample_observed();
        wrong_schema.sidecar_schema_hash = Some("fedcba9876543210".into());
        assert!(verify_pod_candidate_identity(&exp, &wrong_schema).is_err());

        let mut missing_schema = sample_observed();
        missing_schema.sidecar_schema_hash = None;
        let err = verify_pod_candidate_identity(&exp, &missing_schema).unwrap_err();
        assert!(
            err.to_string().contains("SIDECAR_SCHEMA_HASH"),
            "missing schema hash must fail closed: {err}"
        );

        let mut not_ready = sample_observed();
        not_ready.state = "booting".into();
        assert!(verify_pod_candidate_identity(&exp, &not_ready).is_err());
    }

    #[test]
    fn parse_pod_identity_reads_flattened_node_status_logs_and_ssh_probe() {
        let shown = json!({
            "name": "pod-1",
            "state": "ready",
            "status": {
                "version": "0.29.0-dev+g5dc496dd",
                "commit": "5dc496dd06",
                "engine_sha256": "a".repeat(64),
                "executor_sha256": "a".repeat(64)
            }
        });
        let update_doc = json!({
            "machine": "pod-1",
            "strassen_sha256": "b".repeat(64)
        });
        let ssh_json = r#"{"schema_hash":"deadbeefcafebabe","kernel_input_hash":"112233","abi_version":2}"#;

        let obs = parse_pod_identity("pod-1", &shown, Some(&update_doc), None, Some(ssh_json));
        assert_eq!(obs.engine_version.as_deref(), Some("0.29.0-dev+g5dc496dd"));
        assert_eq!(obs.git_sha.as_deref(), Some("5dc496dd06"));
        assert_eq!(obs.engine_sha256.as_deref(), Some("a".repeat(64).as_str()));
        assert_eq!(obs.strassen_sha256.as_deref(), Some("b".repeat(64).as_str()));
        assert_eq!(obs.sidecar_schema_hash.as_deref(), Some("deadbeefcafebabe"));
        assert_eq!(obs.sidecar_abi_version, Some(2));

        // Logs fallback when SSH probe is absent.
        let logs = "INFO engine booted\nINFO sidecar_schema_hash=0123456789abcdef ready\n";
        let obs_logs = parse_pod_identity("pod-1", &shown, None, Some(logs), None);
        assert_eq!(obs_logs.sidecar_schema_hash.as_deref(), Some("0123456789abcdef"));
    }

    #[test]
    fn parse_version_and_pins_helpers() {
        assert_eq!(
            parse_cozy_version_output("cozy 0.29.0-dev+g5dc496dd\n").as_deref(),
            Some("0.29.0-dev+g5dc496dd")
        );
        let kv = parse_kernel_pins_output("sidecar_schema_hash=abcd1234\nabi_version=2\n");
        assert_eq!(kv.schema_hash.as_deref(), Some("abcd1234"));
        assert_eq!(kv.abi_version, Some(2));
        let bare = parse_kernel_pins_output("2\n");
        assert_eq!(bare.abi_version, Some(2));
        assert_eq!(bare.schema_hash, None);
    }

    #[test]
    fn verify_pod_candidate_identity_fails_closed_on_stale_sidecar_sha256_even_with_matching_schema() {
        let mut exp = sample_expected();
        exp.sidecar_sha256 = None;
        exp.kernel_pins_strict = true;
        exp.kernel_pins = vec![KernelPinDigest {
            os: "linux".into(), arch: "x86_64".into(), sm: "sm120".into(), sha256: "d".repeat(64),
        }];
        let mut obs = sample_observed();
        obs.strassen_sha256 = None;
        obs.sidecar_sha256 = Some("e".repeat(64));
        assert!(verify_pod_candidate_identity(&exp, &obs).unwrap_err().to_string().contains("sidecar_sha256 mismatch"));
        obs.sidecar_sha256 = None;
        assert!(verify_pod_candidate_identity(&exp, &obs).unwrap_err().to_string().contains("did not report status.sidecar_sha256"));
        obs.sidecar_sha256 = Some("d".repeat(64));
        assert_eq!(verify_pod_candidate_identity(&exp, &obs).unwrap().sidecar_sha256.as_deref(), Some("d".repeat(64).as_str()));
    }

    #[test]
    fn validate_plan_verification_evidence_fails_closed_on_mismatches_or_missing_telemetry() {
        let clean = vec![(1u64, json!({ "measurements": { "plan_verification_mismatches": 0, "plan_verification_checked_steps": 4 } }))];
        let ok = validate_plan_verification_evidence("pod-1", &clean, "").expect("positive control passes");
        assert_eq!((ok["verified"].as_bool(), ok["total_mismatches"].as_u64(), ok["total_checked_steps"].as_u64()), (Some(true), Some(0), Some(4)));
        // Negative controls:
        assert!(validate_plan_verification_evidence("pod-1", &[(1, json!({ "measurements": { "plan_verification_mismatches": 0, "plan_verification_checked_steps": 0 } }))], "").unwrap_err().to_string().contains("plan_verification_checked_steps=0"));
        assert!(validate_plan_verification_evidence("pod-1", &[(2, json!({ "measurements": { "plan_verification_mismatches": 0 } }))], "").unwrap_err().to_string().contains("plan_verification_checked_steps"));
        assert!(validate_plan_verification_evidence("pod-1", &[(3, json!({ "measurements": { "plan_verification_mismatches": 3, "plan_verification_checked_steps": 4 } }))], "").unwrap_err().to_string().contains("plan_verification_mismatches=3"));
        assert!(validate_plan_verification_evidence("pod-1", &[(4, json!({ "measurements": {} }))], "").unwrap_err().to_string().contains("plan_verification_mismatches"));
        assert!(validate_plan_verification_evidence("pod-1", &clean, "WARN StepVerifier observed plan drift").unwrap_err().to_string().contains("StepVerifier drift/failure"));
    }
}
