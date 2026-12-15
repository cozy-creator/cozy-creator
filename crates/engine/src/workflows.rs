//! Detached sandboxed `.wasm` workflow execution (`WORKFLOWS_V1`, `#4590`).
//!
//! Owner decision (2026-12-15):
//! - Strictly two execution paths: local HTTP/2 scripts OR compiled sandboxed `.wasm` sent to a
//!   machine for detached execution. Raw `.py`/`.sh` host `exec` is never accepted.
//! - Zero WASI capabilities (`wasi:filesystem/*`, `wasi:sockets/*`, `wasi:cli/*`, etc. are refused
//!   at `instantiate_pre` link time).
//! - Strict memory (`ResourceLimiter`), deterministic fuel, and epoch interruption limits.
//! - Native-speed `cozy:media/ops@0.1.0` backed by `strassen-media`.
//! - Local 0ms-hop `call-tool` dispatch into Engine's own `Runs` service, RAM-only SSE event ring
//!   buffer (zero workflow logs persisted to disk), cooperative cancellation propagating to active
//!   child runs, and ephemeral `/dev/shm` scratch scrubbed on exit or cancellation.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use api::error::Error;
use api::machine as v1;
use api::workflow::{
    decode_workflow_wasm, validate_workflow_id, WorkflowEvent, WorkflowEventKind, WorkflowList,
    WorkflowOutput, WorkflowRequest, WorkflowState, WorkflowStatus,
};
use futures_util::Stream;
use strassen_media::{
    decode_webp_lossless_rgba, encode_png_rgb, encode_ppm_rgb, encode_webp_rgb,
    resize_bilinear_rgb8, resize_lanczos3_rgb8, try_decode_ppm_p6, try_decode_wav_stereo_f32,
    RoundingMode,
};
use tokio::sync::broadcast;

use crate::api::auth::VerifiedActor;
use crate::runs::{actor_id, Log as RunLog, Runs};

/// Maximum retained recent workflows in RAM.
const MAX_RETAINED_WORKFLOWS: usize = 256;
/// Maximum RAM-only SSE events buffered per workflow.
const MAX_EVENTS_PER_WORKFLOW: usize = 4096;
/// Default workflow wall-clock timeout (1 hour).
const DEFAULT_WORKFLOW_TIMEOUT_S: u64 = 3600;
/// Maximum permitted workflow wall-clock timeout (24 hours).
const MAX_WORKFLOW_TIMEOUT_S: u64 = 86_400;
/// Default Wasmtime linear memory cap per detached workflow (256 MiB).
const DEFAULT_MAX_MEMORY_BYTES: usize = 256 * 1024 * 1024;
/// Default instruction fuel budget per detached workflow.
const DEFAULT_MAX_FUEL: u64 = 10_000_000_000;
/// Default max table elements per workflow.
const DEFAULT_MAX_TABLE_ELEMENTS: usize = 10_000;
/// Maximum `call-tool` invocations per workflow (prevents infinite spawn bombs).
const DEFAULT_MAX_TOOL_CALLS: u32 = 256;
/// Maximum emitted outputs per workflow.
const DEFAULT_MAX_OUTPUTS: usize = 256;
/// Maximum result JSON size returned by `run()` (16 MiB).
const MAX_RESULT_JSON_BYTES: usize = 16 * 1024 * 1024;
/// Maximum single log message length (16 KiB).
const MAX_LOG_BYTES: usize = 16 * 1024;
/// Epoch watchdog poll interval in milliseconds.
const EPOCH_POLL_INTERVAL_MS: u64 = 10;
/// Maximum live opaque media handles per workflow store.
const MAX_MEDIA_HANDLES: usize = 64;
/// Maximum single decoded media buffer (32 MiB).
const MAX_MEDIA_BUFFER_BYTES: usize = 32 * 1024 * 1024;
/// Maximum total decoded media buffers per workflow store (128 MiB).
const MAX_TOTAL_MEDIA_BYTES: usize = 128 * 1024 * 1024;
/// Maximum image width/height in `cozy:media/ops`.
const MAX_MEDIA_DIMENSION: u32 = 8192;

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as i64)
}

#[cfg_attr(not(feature = "wasm"), allow(dead_code))]
fn normalize_log_level(level: &str) -> &'static str {
    match level.trim().to_ascii_lowercase().as_str() {
        "debug" | "trace" => "debug",
        "warn" | "warning" => "warning",
        "error" | "critical" | "fatal" => "error",
        _ => "info",
    }
}

#[cfg_attr(not(feature = "wasm"), allow(dead_code))]
fn truncate_utf8(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_owned();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s[..end].to_owned()
}

#[cfg_attr(not(feature = "wasm"), allow(dead_code))]
fn validate_output_name(name: &str) -> Result<(), String> {
    if name.is_empty() || name.len() > 128 {
        return Err("output name must be 1..=128 bytes".into());
    }
    if name.starts_with('.') || name.contains("..") {
        return Err(format!("invalid output name {name:?}"));
    }
    if !name
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b'[' | b']'))
    {
        return Err(format!(
            "output name {name:?} contains disallowed characters"
        ));
    }
    Ok(())
}

/// Parse a canonical tool target (`org/package-name/function`, with first-party `_` org
/// silent/dropped when omitted) into `(package, entrypoint, release)`.
pub(crate) fn parse_tool_target(target: &str) -> Result<(String, String, Option<String>), String> {
    let trimmed = target.trim();
    if trimmed.is_empty() {
        return Err("call-tool target must not be empty".into());
    }
    let parsed = api::target::Published::parse(trimmed).map_err(|e| e.message)?;
    let function = parsed.function.ok_or_else(|| {
        format!(
            "call-tool target {trimmed:?} must include a function (expected [org/]package/function)"
        )
    })?;
    Ok((parsed.package, function, parsed.release))
}

/// Convert JSON `WorkflowRequest::params` into guest-facing string values (`get-param(name)`).
fn stringify_params(params: &BTreeMap<String, serde_json::Value>) -> BTreeMap<String, String> {
    params
        .iter()
        .map(|(k, v)| {
            let text = match v {
                serde_json::Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            (k.clone(), text)
        })
        .collect()
}

/// RAII ephemeral `/dev/shm` scratch directory scrubbed automatically on drop or cancellation.
struct ScratchGuard {
    path: PathBuf,
}

impl ScratchGuard {
    fn create(workflow_id: &str) -> Self {
        let base = Self::scratch_root();
        let path = base.join(format!("cozy-wf-{workflow_id}-{}", crate::uuid::simple()));
        let _ = fs::create_dir_all(&path);
        Self { path }
    }

    fn scratch_root() -> PathBuf {
        #[cfg(target_os = "linux")]
        {
            let shm = Path::new("/dev/shm");
            if shm.is_dir() {
                return shm.to_path_buf();
            }
        }
        std::env::temp_dir()
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn scrub(&self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

impl Drop for ScratchGuard {
    fn drop(&mut self) {
        self.scrub();
    }
}

/// Sandbox resource caps for a detached workflow execution.
#[derive(Clone, Debug)]
pub(crate) struct WorkflowLimits {
    pub(crate) max_memory_bytes: usize,
    pub(crate) max_fuel: u64,
    pub(crate) max_table_elements: usize,
    pub(crate) max_tool_calls: u32,
    pub(crate) max_outputs: usize,
    pub(crate) epoch_poll_interval: Duration,
}

impl Default for WorkflowLimits {
    fn default() -> Self {
        Self {
            max_memory_bytes: DEFAULT_MAX_MEMORY_BYTES,
            max_fuel: DEFAULT_MAX_FUEL,
            max_table_elements: DEFAULT_MAX_TABLE_ELEMENTS,
            max_tool_calls: DEFAULT_MAX_TOOL_CALLS,
            max_outputs: DEFAULT_MAX_OUTPUTS,
            epoch_poll_interval: Duration::from_millis(EPOCH_POLL_INTERVAL_MS),
        }
    }
}

/// Host dispatch backend invoked by a running workflow for `call-tool`, `rewrite`, `guide`,
/// `discover`, and child-run cancellation/cleanup.
pub(crate) trait WorkflowDispatcher: Send + Sync {
    fn call_tool(
        &self,
        workflow_id: &str,
        step_index: u32,
        target: &str,
        json_input: &str,
        stays: bool,
        cancel_flag: &AtomicBool,
        on_started: &dyn Fn(&str),
    ) -> Result<(String, String), String>;

    fn rewrite(&self, prompt: &str, model: &str) -> Result<String, String>;

    fn guide(&self, model: &str) -> Result<String, String> {
        let asked = model.trim();
        if asked.is_empty() {
            return serde_json::to_string(api::guides::registry())
                .map_err(|e| format!("guide serialization failed: {e}"));
        }
        if let Some(found) = api::guides::find(asked) {
            return serde_json::to_string(found)
                .map_err(|e| format!("guide serialization failed: {e}"));
        }
        let known: Vec<&str> = api::guides::all()
            .iter()
            .map(|g| g.lineage.as_str())
            .collect();
        Err(format!(
            "guide_not_found: no guide for {asked:?}; available: {}",
            known.join(", ")
        ))
    }

    fn discover(&self, query_json: &str) -> Result<String, String> {
        let query: serde_json::Value = if query_json.trim().is_empty() {
            serde_json::json!({})
        } else {
            serde_json::from_str(query_json)
                .map_err(|e| format!("discover query is not valid JSON: {e}"))?
        };
        let filter = query
            .get("query")
            .or_else(|| query.get("q"))
            .and_then(|v| v.as_str())
            .map(|s| s.to_ascii_lowercase());
        let guides: Vec<serde_json::Value> = api::guides::all()
            .iter()
            .filter(|g| match &filter {
                None => true,
                Some(q) => {
                    g.lineage.to_ascii_lowercase().contains(q)
                        || g.name.to_ascii_lowercase().contains(q)
                        || g.summary.to_ascii_lowercase().contains(q)
                }
            })
            .map(|g| {
                serde_json::json!({
                    "lineage": g.lineage,
                    "name": g.name,
                    "summary": g.summary,
                })
            })
            .collect();
        Ok(serde_json::json!({ "models": guides }).to_string())
    }

    fn cancel_child_run(&self, child_run_id: &str);

    fn purge_child_run(&self, child_run_id: &str);
}

/// Real Engine dispatcher executing `call-tool` locally at 0ms hop latency against `Arc<Runs>`.
struct EngineRunsDispatcher {
    runs: Arc<Runs>,
    actor: VerifiedActor,
}

impl EngineRunsDispatcher {
    fn new(runs: Arc<Runs>, actor: VerifiedActor) -> Self {
        Self { runs, actor }
    }
}

impl WorkflowDispatcher for EngineRunsDispatcher {
    fn call_tool(
        &self,
        workflow_id: &str,
        step_index: u32,
        target: &str,
        json_input: &str,
        _stays: bool,
        cancel_flag: &AtomicBool,
        on_started: &dyn Fn(&str),
    ) -> Result<(String, String), String> {
        if cancel_flag.load(Ordering::Acquire) {
            return Err("cancelled: workflow cancelled before call-tool".into());
        }
        let (package, entrypoint, release) = parse_tool_target(target)?;
        let payload = if json_input.trim().is_empty() {
            None
        } else {
            Some(
                v1::Json::parse(json_input)
                    .map_err(|e| format!("call-tool json-input is not valid JSON: {e}"))?,
            )
        };
        let child_id = format!(
            "{workflow_id}-step-{step_index}-{}",
            &crate::uuid::simple()[..8]
        );
        let req = v1::RunRequest {
            id: child_id.clone(),
            spec: v1::RunSpec {
                kind: v1::RunKind::Call,
                source: Some(v1::Source::Release(v1::Release {
                    package,
                    release: release.unwrap_or_default(),
                    ..Default::default()
                })),
                entrypoint,
                payload,
                ..Default::default()
            },
        };
        let accepted = self
            .runs
            .accept(self.actor, vec![req])
            .map_err(|e| format!("call-tool admission failed ({}): {}", e.code, e.message))?;
        let first = accepted
            .into_iter()
            .next()
            .ok_or_else(|| "call-tool admission returned no result".to_owned())?;
        first.map_err(|e| format!("call-tool refused ({}): {}", e.code, e.message))?;
        on_started(&child_id);

        let mut log = RunLog::default();
        loop {
            if cancel_flag.load(Ordering::Acquire) {
                let _ = self.runs.cancel(self.actor, &child_id);
                return Err("cancelled: workflow cancelled while waiting on child run".into());
            }
            let events = self
                .runs
                .read(self.actor, &child_id, &mut log)
                .map_err(|e| format!("call-tool read failed ({}): {}", e.code, e.message))?;
            for ev in events {
                if let v1::Event::Outcome(outcome) = ev.event {
                    match outcome.status.as_str() {
                        "succeeded" => {
                            let result_val = outcome
                                .result
                                .as_ref()
                                .and_then(|raw| {
                                    serde_json::from_str::<serde_json::Value>(raw.get()).ok()
                                })
                                .unwrap_or_else(|| serde_json::json!({}));
                            let outputs: Vec<serde_json::Value> = outcome
                                .outputs
                                .iter()
                                .map(|p| {
                                    serde_json::json!({
                                        "output": p.output,
                                        "index": p.index,
                                        "digest": p.digest,
                                        "media_type": p.media_type,
                                        "length": p.length,
                                        "asset_ref": format!("run:{}/outputs/{}", child_id, p.output),
                                    })
                                })
                                .collect();
                            let response = serde_json::json!({
                                "run_id": child_id,
                                "status": outcome.status,
                                "result": result_val,
                                "outputs": outputs,
                            });
                            return Ok((child_id, response.to_string()));
                        }
                        "canceled" => {
                            return Err(format!("child run {child_id} was canceled"));
                        }
                        other => {
                            let reason = outcome
                                .reason
                                .map(|r| format!("{}: {}", r.code, r.message))
                                .unwrap_or_else(|| format!("child run ended with status {other}"));
                            return Err(reason);
                        }
                    }
                }
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    fn rewrite(&self, prompt: &str, model: &str) -> Result<String, String> {
        let guide = api::guides::find(model.trim());
        let summary = guide.map(|g| g.summary.as_str()).unwrap_or("");
        if summary.is_empty() {
            Ok(prompt.trim().to_owned())
        } else {
            Ok(format!("{} [model={}]", prompt.trim(), model.trim()))
        }
    }

    fn cancel_child_run(&self, child_run_id: &str) {
        let _ = self.runs.cancel(self.actor, child_run_id);
    }

    fn purge_child_run(&self, child_run_id: &str) {
        let _ = self.runs.purge_artifacts(self.actor, child_run_id);
    }
}

/// Internal per-workflow RAM-only state and event ring buffer.
struct WorkflowRecord {
    owner_actor: String,
    state: WorkflowState,
    events: VecDeque<WorkflowEvent>,
    next_seq: u64,
    active_child_runs: Vec<String>,
    scratch_path: PathBuf,
    cancel_flag: Arc<AtomicBool>,
    dispatcher: Arc<dyn WorkflowDispatcher>,
    tx: broadcast::Sender<WorkflowEvent>,
}

impl WorkflowRecord {
    fn push_event(&mut self, kind: WorkflowEventKind) -> WorkflowEvent {
        self.next_seq += 1;
        let ev = WorkflowEvent {
            seq: self.next_seq,
            at_ms: now_ms(),
            kind,
        };
        if self.events.len() >= MAX_EVENTS_PER_WORKFLOW {
            self.events.pop_front();
        }
        self.events.push_back(ev.clone());
        let _ = self.tx.send(ev.clone());
        ev
    }
}

/// Manager owning all active and recent detached `.wasm` workflows in RAM.
pub(crate) struct WorkflowManager {
    inner: Mutex<WorkflowStore>,
    limits: WorkflowLimits,
}

#[derive(Default)]
struct WorkflowStore {
    order: VecDeque<String>,
    records: HashMap<String, Arc<Mutex<WorkflowRecord>>>,
}

impl WorkflowManager {
    pub(crate) fn new() -> Self {
        Self::with_limits(WorkflowLimits::default())
    }

    pub(crate) fn with_limits(limits: WorkflowLimits) -> Self {
        Self {
            inner: Mutex::new(WorkflowStore::default()),
            limits,
        }
    }

    /// Launch a detached `.wasm` workflow wired to Engine's own `Runs` service.
    pub(crate) fn launch(
        self: &Arc<Self>,
        runs: Arc<Runs>,
        actor: VerifiedActor,
        request: WorkflowRequest,
    ) -> Result<WorkflowState, Error> {
        let dispatcher: Arc<dyn WorkflowDispatcher> =
            Arc::new(EngineRunsDispatcher::new(runs, actor));
        self.launch_with_dispatcher(actor_id(actor), dispatcher, request)
    }

    /// Launch a detached `.wasm` workflow with a custom [`WorkflowDispatcher`] (also used by tests).
    pub(crate) fn launch_with_dispatcher(
        self: &Arc<Self>,
        owner_actor: String,
        dispatcher: Arc<dyn WorkflowDispatcher>,
        request: WorkflowRequest,
    ) -> Result<WorkflowState, Error> {
        let (wasm_bytes, sha256) =
            decode_workflow_wasm(&request.wasm_base64, request.wasm_sha256.as_deref())
                .map_err(|(code, msg)| Error::validation(code, msg))?;

        let id = if request.id.trim().is_empty() {
            format!("wf-{}", &crate::uuid::simple()[..16])
        } else {
            let trimmed = request.id.trim();
            validate_workflow_id(trimmed).map_err(|(code, msg)| Error::validation(code, msg))?;
            trimmed.to_owned()
        };

        // Compile and link-validate synchronously BEFORE spawning so bad or WASI-escaping
        // `.wasm` components fail immediately with 400.
        let compiled = runtime::CompiledWorkflow::from_bytes(&wasm_bytes, self.limits.clone())?;

        let timeout_s = request
            .timeout_s
            .unwrap_or(DEFAULT_WORKFLOW_TIMEOUT_S)
            .clamp(1, MAX_WORKFLOW_TIMEOUT_S);
        let deadline = Some(Instant::now() + Duration::from_secs(timeout_s));
        let params = stringify_params(&request.params);
        let inputs = request.inputs;
        let scratch = ScratchGuard::create(&id);
        let scratch_path = scratch.path().to_path_buf();
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let started_at_ms = now_ms();

        let state = WorkflowState {
            id: id.clone(),
            name: request.name,
            status: WorkflowStatus::Running,
            wasm_sha256: sha256,
            started_at_ms,
            finished_at_ms: None,
            result: None,
            error_code: None,
            error_message: None,
            outputs: Vec::new(),
            child_runs: Vec::new(),
            fuel_consumed: 0,
            machine: None,
        };

        let (tx, _) = broadcast::channel(512);
        let mut rec = WorkflowRecord {
            owner_actor,
            state: state.clone(),
            events: VecDeque::new(),
            next_seq: 0,
            active_child_runs: Vec::new(),
            scratch_path,
            cancel_flag: Arc::clone(&cancel_flag),
            dispatcher: Arc::clone(&dispatcher),
            tx,
        };
        rec.push_event(WorkflowEventKind::Status {
            state: state.clone(),
        });
        let record = Arc::new(Mutex::new(rec));

        {
            let mut store = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if store.records.contains_key(&id) {
                return Err(Error::conflict(
                    "workflow_id_conflict",
                    format!("workflow {id:?} already exists"),
                ));
            }
            while store.order.len() >= MAX_RETAINED_WORKFLOWS {
                if let Some(oldest) = store.order.pop_front() {
                    let removable = match store.records.get(&oldest) {
                        Some(entry) => {
                            let guard = entry.lock().unwrap_or_else(|e| e.into_inner());
                            guard.state.status.is_terminal()
                        }
                        None => true,
                    };
                    if removable {
                        store.records.remove(&oldest);
                    } else {
                        store.order.push_back(oldest);
                        break;
                    }
                }
            }
            store.order.push_back(id.clone());
            store.records.insert(id.clone(), Arc::clone(&record));
        }

        let id_bg = id.clone();
        let record_bg = Arc::clone(&record);
        let dispatcher_bg = Arc::clone(&dispatcher);
        std::thread::Builder::new()
            .name(format!("cozy-wf-{id}"))
            .spawn(move || {
                let _scratch = scratch;
                let run_outcome = compiled.execute(
                    &id_bg,
                    params,
                    inputs,
                    Arc::clone(&cancel_flag),
                    deadline,
                    Arc::clone(&record_bg),
                    Arc::clone(&dispatcher_bg),
                );
                let finished_at_ms = now_ms();
                let (children_to_purge, emitted_refs) = {
                    let mut guard = record_bg.lock().unwrap_or_else(|e| e.into_inner());
                    guard.active_child_runs.clear();
                    if !guard.state.status.is_terminal() {
                        match run_outcome {
                            Ok((response_json, fuel)) => {
                                guard.state.status = WorkflowStatus::Succeeded;
                                guard.state.result = Some(response_json);
                                guard.state.fuel_consumed = fuel;
                                guard.state.finished_at_ms = Some(finished_at_ms);
                            }
                            Err(WorkflowRunError::Cancelled) => {
                                guard.state.status = WorkflowStatus::Canceled;
                                guard.state.error_code = Some("cancelled".into());
                                guard.state.error_message = Some("workflow cancelled".into());
                                guard.state.finished_at_ms = Some(finished_at_ms);
                            }
                            Err(WorkflowRunError::Failed { code, message }) => {
                                guard.state.status = WorkflowStatus::Failed;
                                guard.state.error_code = Some(code.to_owned());
                                guard.state.error_message = Some(message);
                                guard.state.finished_at_ms = Some(finished_at_ms);
                            }
                        }
                        let final_state = guard.state.clone();
                        guard.push_event(WorkflowEventKind::Done { state: final_state });
                    }
                    let emitted: Vec<String> = guard
                        .state
                        .outputs
                        .iter()
                        .map(|o| o.artifact_ref.clone())
                        .collect();
                    let children = guard.state.child_runs.clone();
                    (children, emitted)
                };
                // Zero-trace cleanup of ephemeral intermediate child runs that were not emitted
                // as final workflow outputs.
                for child_id in children_to_purge {
                    let keep = emitted_refs.iter().any(|r| r.contains(&child_id));
                    if !keep {
                        dispatcher_bg.purge_child_run(&child_id);
                    }
                }
                // `_scratch` drops here and removes the `/dev/shm` scratch directory.
            })
            .map_err(|e| {
                Error::internal(
                    "workflow_spawn_failed",
                    format!("failed to spawn workflow thread: {e}"),
                )
            })?;

        Ok(state)
    }

    /// List active and recent workflows visible to `actor`, newest first.
    pub(crate) fn list(&self, actor: VerifiedActor) -> WorkflowList {
        let reader = actor_id(actor);
        let records: Vec<Arc<Mutex<WorkflowRecord>>> = {
            let store = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            store
                .order
                .iter()
                .rev()
                .filter_map(|id| store.records.get(id).cloned())
                .collect()
        };
        let mut workflows = Vec::new();
        for rec in records {
            let guard = rec.lock().unwrap_or_else(|e| e.into_inner());
            if actor.owner || guard.owner_actor == reader {
                workflows.push(guard.state.clone());
            }
        }
        WorkflowList { workflows }
    }

    fn lookup(&self, actor: VerifiedActor, id: &str) -> Result<Arc<Mutex<WorkflowRecord>>, Error> {
        let reader = actor_id(actor);
        let rec = {
            let store = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            store.records.get(id).cloned()
        }
        .ok_or_else(|| {
            Error::not_found("workflow_not_found", format!("no workflow named {id:?}"))
        })?;
        {
            let guard = rec.lock().unwrap_or_else(|e| e.into_inner());
            if !actor.owner && guard.owner_actor != reader {
                return Err(Error::not_found(
                    "workflow_not_found",
                    format!("no workflow named {id:?}"),
                ));
            }
        }
        Ok(rec)
    }

    /// Fetch the current snapshot of workflow `id`.
    pub(crate) fn get(&self, actor: VerifiedActor, id: &str) -> Result<WorkflowState, Error> {
        let rec = self.lookup(actor, id)?;
        let guard = rec.lock().unwrap_or_else(|e| e.into_inner());
        Ok(guard.state.clone())
    }

    /// Subscribe to workflow `id`'s RAM-only SSE event stream, replaying events after `after_seq`.
    pub(crate) fn follow(
        &self,
        actor: VerifiedActor,
        id: &str,
        after_seq: u64,
    ) -> Result<impl Stream<Item = Result<WorkflowEvent, Error>> + Send + 'static, Error> {
        let rec = self.lookup(actor, id)?;
        let (backlog, rx, done) = {
            let guard = rec.lock().unwrap_or_else(|e| e.into_inner());
            let backlog: VecDeque<WorkflowEvent> = guard
                .events
                .iter()
                .filter(|ev| ev.seq > after_seq)
                .cloned()
                .collect();
            let rx = guard.tx.subscribe();
            let done = guard.state.status.is_terminal();
            (backlog, rx, done)
        };
        let last_seen = backlog.back().map(|ev| ev.seq).unwrap_or(after_seq);
        let stream = futures_util::stream::unfold(
            (backlog, rx, done, last_seen),
            |(mut backlog, mut rx, done, mut last_seen)| async move {
                if let Some(ev) = backlog.pop_front() {
                    let is_done = matches!(ev.kind, WorkflowEventKind::Done { .. });
                    let next_done = done && backlog.is_empty();
                    return Some((Ok(ev), (backlog, rx, is_done || next_done, last_seen)));
                }
                if done {
                    return None;
                }
                loop {
                    match rx.recv().await {
                        Ok(ev) => {
                            if ev.seq <= last_seen {
                                continue;
                            }
                            last_seen = ev.seq;
                            let is_done = matches!(ev.kind, WorkflowEventKind::Done { .. });
                            return Some((Ok(ev), (backlog, rx, is_done, last_seen)));
                        }
                        Err(broadcast::error::RecvError::Lagged(_)) => continue,
                        Err(broadcast::error::RecvError::Closed) => return None,
                    }
                }
            },
        );
        Ok(stream)
    }

    /// Cancel workflow `id`, propagate cancellation to every active child run, and scrub `/dev/shm`
    /// scratch intermediates immediately.
    pub(crate) fn cancel(&self, actor: VerifiedActor, id: &str) -> Result<WorkflowState, Error> {
        let rec = self.lookup(actor, id)?;
        let (state, active_children, dispatcher, scratch_path) = {
            let mut guard = rec.lock().unwrap_or_else(|e| e.into_inner());
            guard.cancel_flag.store(true, Ordering::Release);
            let active = guard.active_child_runs.clone();
            let dispatcher = Arc::clone(&guard.dispatcher);
            let scratch_path = guard.scratch_path.clone();
            if !guard.state.status.is_terminal() {
                guard.state.status = WorkflowStatus::Canceled;
                guard.state.error_code = Some("cancelled".into());
                guard.state.error_message = Some("workflow cancelled".into());
                guard.state.finished_at_ms = Some(now_ms());
                let final_state = guard.state.clone();
                guard.push_event(WorkflowEventKind::Done { state: final_state });
            }
            (guard.state.clone(), active, dispatcher, scratch_path)
        };
        for child_id in active_children {
            dispatcher.cancel_child_run(&child_id);
        }
        let _ = fs::remove_dir_all(&scratch_path);
        Ok(state)
    }
}

#[cfg_attr(not(feature = "wasm"), allow(dead_code))]
enum WorkflowRunError {
    Cancelled,
    Failed { code: &'static str, message: String },
}

#[cfg_attr(not(feature = "wasm"), allow(dead_code))]
struct DecodedImage {
    width: u32,
    height: u32,
    rgb: Vec<u8>,
}

#[cfg_attr(not(feature = "wasm"), allow(dead_code))]
struct DecodedAudio {
    sample_rate: u32,
    left: Vec<f32>,
    right: Vec<f32>,
}

#[cfg_attr(not(feature = "wasm"), allow(dead_code))]
struct MediaHandleTable {
    next_handle: u32,
    images: BTreeMap<u32, DecodedImage>,
    audios: BTreeMap<u32, DecodedAudio>,
    total_bytes: usize,
}

#[cfg_attr(not(feature = "wasm"), allow(dead_code))]
impl MediaHandleTable {
    fn new() -> Self {
        Self {
            next_handle: 1,
            images: BTreeMap::new(),
            audios: BTreeMap::new(),
            total_bytes: 0,
        }
    }

    fn alloc_handle(&mut self) -> Result<u32, String> {
        let count = self.images.len().saturating_add(self.audios.len());
        if count >= MAX_MEDIA_HANDLES {
            return Err(format!(
                "media_handle_limit_exceeded: at most {MAX_MEDIA_HANDLES} live media handles permitted"
            ));
        }
        let h = self.next_handle;
        self.next_handle = self
            .next_handle
            .checked_add(1)
            .ok_or_else(|| "media handle space exhausted".to_owned())?;
        Ok(h)
    }

    fn reserve_bytes(&mut self, bytes: usize) -> Result<(), String> {
        if bytes > MAX_MEDIA_BUFFER_BYTES {
            return Err(format!(
                "media buffer {bytes} bytes exceeds {MAX_MEDIA_BUFFER_BYTES} byte limit"
            ));
        }
        let next = self.total_bytes.saturating_add(bytes);
        if next > MAX_TOTAL_MEDIA_BYTES {
            return Err(format!(
                "aggregate media buffers {next} bytes exceed {MAX_TOTAL_MEDIA_BYTES} byte limit"
            ));
        }
        self.total_bytes = next;
        Ok(())
    }

    fn decode_image(&mut self, bytes: &[u8]) -> Result<u32, String> {
        if bytes.is_empty() || bytes.len() > MAX_MEDIA_BUFFER_BYTES {
            return Err("invalid image payload size".into());
        }
        let (width, height, rgb) = if let Some(decoded) =
            strassen_media::image::try_decode_png(bytes, false)
        {
            decoded
        } else if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
            let (rgba, w, h) = decode_webp_lossless_rgba(bytes)
                .map_err(|e| format!("decode_image (webp): {e}"))?;
            let mut rgb = Vec::with_capacity((rgba.len() / 4) * 3);
            for px in rgba.chunks_exact(4) {
                rgb.extend_from_slice(&px[..3]);
            }
            (w, h, rgb)
        } else if let Some(decoded) = try_decode_ppm_p6(bytes) {
            decoded
        } else {
            return Err("unsupported image format (expected PNG, lossless WebP, or PPM P6)".into());
        };
        if width == 0 || height == 0 || width > MAX_MEDIA_DIMENSION || height > MAX_MEDIA_DIMENSION
        {
            return Err(format!("image dimensions {width}x{height} out of bounds"));
        }
        self.reserve_bytes(rgb.len())?;
        let handle = match self.alloc_handle() {
            Ok(h) => h,
            Err(e) => {
                self.total_bytes = self.total_bytes.saturating_sub(rgb.len());
                return Err(e);
            }
        };
        self.images
            .insert(handle, DecodedImage { width, height, rgb });
        Ok(handle)
    }

    fn image_meta(&self, handle: u32) -> Result<(u32, u32, u8), String> {
        let img = self
            .images
            .get(&handle)
            .ok_or_else(|| format!("unknown image handle {handle}"))?;
        Ok((img.width, img.height, 3))
    }

    fn resize_image(
        &mut self,
        handle: u32,
        width: u32,
        height: u32,
        filter: &str,
    ) -> Result<u32, String> {
        if width == 0 || height == 0 || width > MAX_MEDIA_DIMENSION || height > MAX_MEDIA_DIMENSION
        {
            return Err(format!("resize dimensions {width}x{height} out of bounds"));
        }
        let dst_bytes = (width as usize)
            .checked_mul(height as usize)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| "resize buffer overflow".to_owned())?;
        if dst_bytes > MAX_MEDIA_BUFFER_BYTES
            || self.total_bytes.saturating_add(dst_bytes) > MAX_TOTAL_MEDIA_BYTES
        {
            return Err("resize target exceeds media memory budget".into());
        }
        let src = self
            .images
            .get(&handle)
            .ok_or_else(|| format!("unknown image handle {handle}"))?;
        let resized = match filter.trim().to_ascii_lowercase().as_str() {
            "" | "lanczos" | "lanczos3" => resize_lanczos3_rgb8(
                &src.rgb,
                src.width as usize,
                src.height as usize,
                width as usize,
                height as usize,
                RoundingMode::HalfAwayFromZero,
            ),
            "bilinear" => resize_bilinear_rgb8(
                &src.rgb,
                src.width as usize,
                src.height as usize,
                width as usize,
                height as usize,
                RoundingMode::HalfAwayFromZero,
            ),
            other => return Err(format!("unsupported resize filter {other:?}")),
        }
        .map_err(|e| format!("resize_image: {e}"))?;
        self.reserve_bytes(resized.len())?;
        let new_handle = match self.alloc_handle() {
            Ok(h) => h,
            Err(e) => {
                self.total_bytes = self.total_bytes.saturating_sub(resized.len());
                return Err(e);
            }
        };
        self.images.insert(
            new_handle,
            DecodedImage {
                width,
                height,
                rgb: resized,
            },
        );
        Ok(new_handle)
    }

    fn encode_image(&self, handle: u32, format: &str) -> Result<Vec<u8>, String> {
        let img = self
            .images
            .get(&handle)
            .ok_or_else(|| format!("unknown image handle {handle}"))?;
        match format.trim().to_ascii_lowercase().as_str() {
            "" | "png" => encode_png_rgb(&img.rgb, img.width, img.height),
            "webp" => encode_webp_rgb(&img.rgb, img.width, img.height),
            "ppm" => encode_ppm_rgb(&img.rgb, img.width, img.height),
            other => return Err(format!("unsupported image format {other:?}")),
        }
        .map_err(|e| format!("encode_image: {e}"))
    }

    fn drop_image(&mut self, handle: u32) {
        if let Some(img) = self.images.remove(&handle) {
            self.total_bytes = self.total_bytes.saturating_sub(img.rgb.len());
        }
    }

    fn decode_audio(&mut self, bytes: &[u8]) -> Result<u32, String> {
        if bytes.is_empty() || bytes.len() > MAX_MEDIA_BUFFER_BYTES {
            return Err("invalid audio payload size".into());
        }
        let sample_rate = parse_wav_sample_rate(bytes).unwrap_or(44_100);
        let (left, right) = try_decode_wav_stereo_f32(bytes)
            .ok_or_else(|| "unsupported audio format (expected RIFF/WAVE PCM16/f32)".to_owned())?;
        let byte_len = (left.len().saturating_add(right.len())).saturating_mul(4);
        self.reserve_bytes(byte_len)?;
        let handle = match self.alloc_handle() {
            Ok(h) => h,
            Err(e) => {
                self.total_bytes = self.total_bytes.saturating_sub(byte_len);
                return Err(e);
            }
        };
        self.audios.insert(
            handle,
            DecodedAudio {
                sample_rate,
                left,
                right,
            },
        );
        Ok(handle)
    }

    fn audio_meta(&self, handle: u32) -> Result<(u32, u16, u64), String> {
        let audio = self
            .audios
            .get(&handle)
            .ok_or_else(|| format!("unknown audio handle {handle}"))?;
        Ok((audio.sample_rate, 2, audio.left.len() as u64))
    }

    fn encode_audio(&self, handle: u32, format: &str) -> Result<Vec<u8>, String> {
        let audio = self
            .audios
            .get(&handle)
            .ok_or_else(|| format!("unknown audio handle {handle}"))?;
        match format.trim().to_ascii_lowercase().as_str() {
            "" | "wav" => encode_wav_stereo_pcm16(audio.sample_rate, &audio.left, &audio.right),
            other => Err(format!("unsupported audio format {other:?}")),
        }
    }

    fn drop_audio(&mut self, handle: u32) {
        if let Some(audio) = self.audios.remove(&handle) {
            let byte_len = (audio.left.len().saturating_add(audio.right.len())).saturating_mul(4);
            self.total_bytes = self.total_bytes.saturating_sub(byte_len);
        }
    }
}

#[cfg_attr(not(feature = "wasm"), allow(dead_code))]
fn parse_wav_sample_rate(bytes: &[u8]) -> Option<u32> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return None;
    }
    let mut pos = 12usize;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().ok()?) as usize;
        let body_start = pos + 8;
        let body_end = body_start.checked_add(size)?;
        if body_end > bytes.len() {
            return None;
        }
        if id == b"fmt " && size >= 16 {
            let sr = u32::from_le_bytes(bytes[body_start + 4..body_start + 8].try_into().ok()?);
            return (sr > 0).then_some(sr);
        }
        pos = body_end.checked_add(size & 1)?;
    }
    None
}

#[cfg_attr(not(feature = "wasm"), allow(dead_code))]
fn encode_wav_stereo_pcm16(
    sample_rate: u32,
    left: &[f32],
    right: &[f32],
) -> Result<Vec<u8>, String> {
    let frames = left.len().min(right.len());
    let data_bytes = frames
        .checked_mul(4)
        .ok_or_else(|| "WAV length overflow".to_owned())?;
    let data_u32 =
        u32::try_from(data_bytes).map_err(|_| "WAV payload exceeds 4 GiB RIFF limit".to_owned())?;
    let riff_size = data_u32
        .checked_add(36)
        .ok_or_else(|| "RIFF chunk size overflow".to_owned())?;
    let sr = sample_rate.max(1);
    let byte_rate = sr.saturating_mul(4);

    let mut out = Vec::with_capacity(44 + data_bytes);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&sr.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&4u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_u32.to_le_bytes());
    for i in 0..frames {
        let l = (left[i].clamp(-1.0, 1.0) * 32767.0).round() as i16;
        let r = (right[i].clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out.extend_from_slice(&l.to_le_bytes());
        out.extend_from_slice(&r.to_le_bytes());
    }
    Ok(out)
}

#[cfg(feature = "wasm")]
mod runtime {
    use super::*;
    use wasmtime::component::{Component, InstancePre, Linker};
    use wasmtime::{
        Config, Engine, OptLevel, ResourceLimiter, Store, StoreLimits, StoreLimitsBuilder, Trap,
    };

    #[allow(unreachable_pub)]
    mod workflow_bindings {
        wasmtime::component::bindgen!({
            path: "../cozy-runtime/wit",
            world: "cozy:workflow/runtime@0.1.0",
        });
    }

    struct TrackingLimits {
        inner: StoreLimits,
        max_memory_bytes: usize,
        total_memory_bytes: usize,
        memory_denied: bool,
    }

    impl TrackingLimits {
        fn new(max_memory_bytes: usize, max_table_elements: usize) -> Self {
            let inner = StoreLimitsBuilder::new()
                .memory_size(max_memory_bytes)
                .table_elements(max_table_elements)
                .instances(10)
                .tables(10)
                .memories(2)
                .trap_on_grow_failure(false)
                .build();
            Self {
                inner,
                max_memory_bytes,
                total_memory_bytes: 0,
                memory_denied: false,
            }
        }
    }

    impl ResourceLimiter for TrackingLimits {
        fn memory_growing(
            &mut self,
            current: usize,
            desired: usize,
            maximum: Option<usize>,
        ) -> wasmtime::Result<bool> {
            let next_total = self
                .total_memory_bytes
                .saturating_sub(current)
                .saturating_add(desired);
            if next_total > self.max_memory_bytes {
                self.memory_denied = true;
                return Ok(false);
            }
            match self.inner.memory_growing(current, desired, maximum) {
                Ok(true) => {
                    self.total_memory_bytes = next_total;
                    Ok(true)
                }
                Ok(false) => {
                    self.memory_denied = true;
                    Ok(false)
                }
                Err(err) => {
                    self.memory_denied = true;
                    Err(err)
                }
            }
        }

        fn table_growing(
            &mut self,
            current: usize,
            desired: usize,
            maximum: Option<usize>,
        ) -> wasmtime::Result<bool> {
            self.inner.table_growing(current, desired, maximum)
        }

        fn instances(&self) -> usize {
            self.inner.instances()
        }

        fn tables(&self) -> usize {
            self.inner.tables()
        }

        fn memories(&self) -> usize {
            self.inner.memories()
        }
    }

    struct HostState {
        limits: TrackingLimits,
        workflow_id: String,
        params: BTreeMap<String, String>,
        inputs: BTreeMap<String, String>,
        max_tool_calls: u32,
        tool_calls: u32,
        max_outputs: usize,
        emitted_outputs: usize,
        cancel_flag: Arc<AtomicBool>,
        record: Arc<Mutex<WorkflowRecord>>,
        dispatcher: Arc<dyn WorkflowDispatcher>,
        media: MediaHandleTable,
    }

    impl workflow_bindings::cozy::workflow::host::Host for HostState {
        fn call_tool(
            &mut self,
            target: String,
            json_input: String,
            stays: bool,
        ) -> Result<String, String> {
            if self.cancel_flag.load(Ordering::Acquire) {
                return Err("cancelled: workflow cancellation requested".into());
            }
            let target_trimmed = target.trim().to_owned();
            if target_trimmed.is_empty() {
                return Err("call-tool target must not be empty".into());
            }
            if self.tool_calls >= self.max_tool_calls {
                return Err(format!(
                    "tool_call_limit_exceeded: workflow exceeded max {} call-tool calls",
                    self.max_tool_calls
                ));
            }
            self.tool_calls += 1;
            let step_index = self.tool_calls;
            let rec_for_start = Arc::clone(&self.record);
            let target_for_start = target_trimmed.clone();
            let started_id: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
            let started_id_cb = Arc::clone(&started_id);

            let res = self.dispatcher.call_tool(
                &self.workflow_id,
                step_index,
                &target_trimmed,
                &json_input,
                stays,
                &self.cancel_flag,
                &move |run_id: &str| {
                    *started_id_cb.lock().unwrap_or_else(|e| e.into_inner()) =
                        Some(run_id.to_owned());
                    let mut guard = rec_for_start.lock().unwrap_or_else(|e| e.into_inner());
                    guard.active_child_runs.push(run_id.to_owned());
                    guard.state.child_runs.push(run_id.to_owned());
                    guard.push_event(WorkflowEventKind::Step {
                        target: target_for_start.clone(),
                        run_id: run_id.to_owned(),
                        status: "running".into(),
                    });
                },
            );

            let run_id_opt = started_id.lock().unwrap_or_else(|e| e.into_inner()).clone();
            let final_status = match &res {
                Ok(_) => "succeeded",
                Err(_) if self.cancel_flag.load(Ordering::Acquire) => "canceled",
                Err(_) => "failed",
            };
            {
                let mut guard = self.record.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(ref run_id) = run_id_opt {
                    guard.active_child_runs.retain(|id| id != run_id);
                    guard.push_event(WorkflowEventKind::Step {
                        target: target_trimmed,
                        run_id: run_id.clone(),
                        status: final_status.into(),
                    });
                }
            }
            res.map(|(_, body)| body)
        }

        fn rewrite(&mut self, prompt: String, model: String) -> Result<String, String> {
            if self.cancel_flag.load(Ordering::Acquire) {
                return Err("cancelled: workflow cancellation requested".into());
            }
            self.dispatcher.rewrite(&prompt, model.trim())
        }

        fn guide(&mut self, model: String) -> Result<String, String> {
            self.dispatcher.guide(model.trim())
        }

        fn discover(&mut self, query_json: String) -> Result<String, String> {
            self.dispatcher.discover(&query_json)
        }

        fn emit_output(&mut self, name: String, artifact_ref: String) -> Result<(), String> {
            validate_output_name(&name)?;
            let artifact_ref = artifact_ref.trim().to_owned();
            if artifact_ref.is_empty() || artifact_ref.len() > 1024 {
                return Err("artifact-ref must be 1..=1024 bytes".into());
            }
            if self.emitted_outputs >= self.max_outputs {
                return Err(format!(
                    "output_count_limit_exceeded: workflow exceeded max {} emitted outputs",
                    self.max_outputs
                ));
            }
            self.emitted_outputs += 1;
            let mut guard = self.record.lock().unwrap_or_else(|e| e.into_inner());
            guard.state.outputs.push(WorkflowOutput {
                name: name.clone(),
                artifact_ref: artifact_ref.clone(),
            });
            guard.push_event(WorkflowEventKind::Output { name, artifact_ref });
            Ok(())
        }

        fn log(&mut self, level: String, msg: String) {
            let level = normalize_log_level(&level).to_owned();
            let message = truncate_utf8(&msg, MAX_LOG_BYTES);
            let mut guard = self.record.lock().unwrap_or_else(|e| e.into_inner());
            guard.push_event(WorkflowEventKind::Log { level, message });
        }

        fn get_param(&mut self, name: String) -> Option<String> {
            self.params.get(&name).cloned()
        }

        fn get_input(&mut self, name: String) -> Option<String> {
            self.inputs.get(&name).cloned()
        }
    }

    impl workflow_bindings::cozy::media::ops::Host for HostState {
        fn decode_image(&mut self, bytes: Vec<u8>) -> Result<u32, String> {
            self.media.decode_image(&bytes)
        }

        fn image_meta(
            &mut self,
            handle: u32,
        ) -> Result<workflow_bindings::cozy::media::ops::ImageInfo, String> {
            let (width, height, channels) = self.media.image_meta(handle)?;
            Ok(workflow_bindings::cozy::media::ops::ImageInfo {
                width,
                height,
                channels,
            })
        }

        fn resize_image(
            &mut self,
            handle: u32,
            width: u32,
            height: u32,
            filter: String,
        ) -> Result<u32, String> {
            self.media.resize_image(handle, width, height, &filter)
        }

        fn encode_image(&mut self, handle: u32, format: String) -> Result<Vec<u8>, String> {
            self.media.encode_image(handle, &format)
        }

        fn drop_image(&mut self, handle: u32) {
            self.media.drop_image(handle);
        }

        fn decode_audio(&mut self, bytes: Vec<u8>) -> Result<u32, String> {
            self.media.decode_audio(&bytes)
        }

        fn audio_meta(
            &mut self,
            handle: u32,
        ) -> Result<workflow_bindings::cozy::media::ops::AudioInfo, String> {
            let (sample_rate, channels, frames) = self.media.audio_meta(handle)?;
            Ok(workflow_bindings::cozy::media::ops::AudioInfo {
                sample_rate,
                channels,
                frames,
            })
        }

        fn encode_audio(&mut self, handle: u32, format: String) -> Result<Vec<u8>, String> {
            self.media.encode_audio(handle, &format)
        }

        fn drop_audio(&mut self, handle: u32) {
            self.media.drop_audio(handle);
        }
    }

    struct WatchdogGuard {
        done: Arc<AtomicBool>,
        handle: Option<std::thread::JoinHandle<()>>,
    }

    impl WatchdogGuard {
        fn spawn(
            engine: Engine,
            cancel_flag: Arc<AtomicBool>,
            deadline: Option<Instant>,
            poll_interval: Duration,
        ) -> Result<Self, WorkflowRunError> {
            let done = Arc::new(AtomicBool::new(false));
            let done_bg = Arc::clone(&done);
            let handle = std::thread::Builder::new()
                .name("cozy-wf-epoch".into())
                .spawn(move || {
                    while !done_bg.load(Ordering::Relaxed) {
                        let timed_out = deadline.is_some_and(|dl| Instant::now() >= dl);
                        if cancel_flag.load(Ordering::Relaxed) || timed_out {
                            engine.increment_epoch();
                            break;
                        }
                        std::thread::sleep(poll_interval);
                    }
                })
                .map_err(|e| WorkflowRunError::Failed {
                    code: "wasm_io_error",
                    message: format!("failed to spawn epoch watchdog: {e}"),
                })?;
            Ok(Self {
                done,
                handle: Some(handle),
            })
        }
    }

    impl Drop for WatchdogGuard {
        fn drop(&mut self) {
            self.done.store(true, Ordering::Relaxed);
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
        }
    }

    pub(super) struct CompiledWorkflow {
        engine: Engine,
        instance_pre: InstancePre<HostState>,
        limits: WorkflowLimits,
    }

    impl CompiledWorkflow {
        pub(super) fn from_bytes(bytes: &[u8], limits: WorkflowLimits) -> Result<Self, Error> {
            let mut engine_cfg = Config::new();
            engine_cfg.wasm_component_model(true);
            engine_cfg.consume_fuel(true);
            engine_cfg.epoch_interruption(true);
            engine_cfg.cranelift_opt_level(OptLevel::Speed);
            let engine = Engine::new(&engine_cfg)
                .map_err(|e| Error::internal("wasm_compile_failed", format!("engine init: {e}")))?;

            let component = Component::new(&engine, bytes)
                .map_err(|e| Error::validation("wasm_compile_failed", format!("{e}")))?;

            let mut linker: Linker<HostState> = Linker::new(&engine);
            workflow_bindings::Runtime::add_to_linker::<_, wasmtime::component::HasSelf<_>>(
                &mut linker,
                |state| state,
            )
            .map_err(|e| {
                Error::internal("wasm_instantiate_failed", format!("linker setup: {e}"))
            })?;
            let instance_pre = linker
                .instantiate_pre(&component)
                .map_err(|e| Error::validation("wasm_instantiate_failed", format!("{e}")))?;

            Ok(Self {
                engine,
                instance_pre,
                limits,
            })
        }

        #[allow(clippy::too_many_arguments)]
        pub(super) fn execute(
            &self,
            workflow_id: &str,
            params: BTreeMap<String, String>,
            inputs: BTreeMap<String, String>,
            cancel_flag: Arc<AtomicBool>,
            deadline: Option<Instant>,
            record: Arc<Mutex<WorkflowRecord>>,
            dispatcher: Arc<dyn WorkflowDispatcher>,
        ) -> Result<(String, u64), WorkflowRunError> {
            if cancel_flag.load(Ordering::Acquire) {
                return Err(WorkflowRunError::Cancelled);
            }
            let state = HostState {
                limits: TrackingLimits::new(
                    self.limits.max_memory_bytes,
                    self.limits.max_table_elements,
                ),
                workflow_id: workflow_id.to_owned(),
                params,
                inputs,
                max_tool_calls: self.limits.max_tool_calls,
                tool_calls: 0,
                max_outputs: self.limits.max_outputs,
                emitted_outputs: 0,
                cancel_flag: Arc::clone(&cancel_flag),
                record,
                dispatcher,
                media: MediaHandleTable::new(),
            };
            let mut store = Store::new(&self.engine, state);
            store.limiter(|s| &mut s.limits);
            store
                .set_fuel(self.limits.max_fuel)
                .map_err(|e| WorkflowRunError::Failed {
                    code: "wasm_instantiate_failed",
                    message: format!("set_fuel: {e}"),
                })?;
            store.set_epoch_deadline(1);

            let _watchdog = WatchdogGuard::spawn(
                self.engine.clone(),
                Arc::clone(&cancel_flag),
                deadline,
                self.limits.epoch_poll_interval,
            )?;

            let instance = self.instance_pre.instantiate(&mut store).map_err(|e| {
                classify_error(&store.data().limits, e, cancel_flag.load(Ordering::Acquire))
            })?;
            let rt = workflow_bindings::Runtime::new(&mut store, &instance).map_err(|e| {
                WorkflowRunError::Failed {
                    code: "wasm_instantiate_failed",
                    message: format!("{e}"),
                }
            })?;

            let call_res = rt.call_run(&mut store);
            let cancelled = cancel_flag.load(Ordering::Acquire)
                || deadline.is_some_and(|dl| Instant::now() >= dl);
            drop(_watchdog);

            if cancelled {
                return Err(WorkflowRunError::Cancelled);
            }
            let guest_res =
                call_res.map_err(|e| classify_error(&store.data().limits, e, cancelled))?;
            let response_json = guest_res.map_err(|msg| WorkflowRunError::Failed {
                code: "wasm_guest_error",
                message: msg,
            })?;
            if response_json.len() > MAX_RESULT_JSON_BYTES {
                return Err(WorkflowRunError::Failed {
                    code: "wasm_output_limit_exceeded",
                    message: format!(
                        "workflow result size {} bytes exceeds {} byte limit",
                        response_json.len(),
                        MAX_RESULT_JSON_BYTES
                    ),
                });
            }
            let remaining_fuel = store.get_fuel().unwrap_or(0);
            let consumed = self.limits.max_fuel.saturating_sub(remaining_fuel);
            Ok((response_json, consumed))
        }
    }

    fn classify_error(
        limits: &TrackingLimits,
        err: wasmtime::Error,
        cancelled: bool,
    ) -> WorkflowRunError {
        if cancelled {
            return WorkflowRunError::Cancelled;
        }
        if let Some(trap) = err.downcast_ref::<Trap>() {
            match trap {
                Trap::Interrupt => return WorkflowRunError::Cancelled,
                Trap::OutOfFuel => {
                    return WorkflowRunError::Failed {
                        code: "wasm_fuel_exhausted",
                        message: "workflow exceeded fuel budget".into(),
                    };
                }
                _ => {}
            }
        }
        let msg = format!("{err:#}");
        if limits.memory_denied
            || msg.contains("memory minimum size")
            || msg.contains("exceeds memory limits")
            || msg.contains("memory_size")
            || msg.contains("failed to grow memory")
        {
            return WorkflowRunError::Failed {
                code: "wasm_memory_limit_exceeded",
                message: msg,
            };
        }
        if msg.contains("all fuel consumed") || msg.contains("out of fuel") {
            return WorkflowRunError::Failed {
                code: "wasm_fuel_exhausted",
                message: "workflow exceeded fuel budget".into(),
            };
        }
        if msg.contains("epoch") && msg.contains("interrupt") {
            return WorkflowRunError::Cancelled;
        }
        WorkflowRunError::Failed {
            code: "wasm_trap",
            message: msg,
        }
    }
}

#[cfg(not(feature = "wasm"))]
mod runtime {
    use super::*;

    pub(super) struct CompiledWorkflow;

    impl CompiledWorkflow {
        pub(super) fn from_bytes(_bytes: &[u8], _limits: WorkflowLimits) -> Result<Self, Error> {
            Err(Error::new(
                api::error::Kind::Unavailable,
                "wasm_runtime_disabled",
                "detached .wasm workflows are disabled in this Engine build (compile with `--features wasm`)",
            ))
        }

        #[allow(clippy::too_many_arguments)]
        pub(super) fn execute(
            &self,
            _workflow_id: &str,
            _params: BTreeMap<String, String>,
            _inputs: BTreeMap<String, String>,
            _cancel_flag: Arc<AtomicBool>,
            _deadline: Option<Instant>,
            _record: Arc<Mutex<WorkflowRecord>>,
            _dispatcher: Arc<dyn WorkflowDispatcher>,
        ) -> Result<(String, u64), WorkflowRunError> {
            Err(WorkflowRunError::Failed {
                code: "wasm_runtime_disabled",
                message: "wasm runtime disabled".into(),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine as _;

    fn owner_actor() -> VerifiedActor {
        VerifiedActor {
            public_key: [7u8; 32],
            owner: true,
        }
    }

    #[derive(Default)]
    struct MockDispatcher {
        calls: Mutex<Vec<(String, String, bool)>>,
        canceled: Mutex<Vec<String>>,
        purged: Mutex<Vec<String>>,
        block_until_cancel: AtomicBool,
    }

    impl WorkflowDispatcher for MockDispatcher {
        fn call_tool(
            &self,
            workflow_id: &str,
            step_index: u32,
            target: &str,
            json_input: &str,
            stays: bool,
            cancel_flag: &AtomicBool,
            on_started: &dyn Fn(&str),
        ) -> Result<(String, String), String> {
            let run_id = format!("{workflow_id}-mock-{step_index}");
            on_started(&run_id);
            self.calls
                .lock()
                .unwrap()
                .push((target.to_owned(), json_input.to_owned(), stays));
            if self.block_until_cancel.load(Ordering::Acquire) {
                while !cancel_flag.load(Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(10));
                }
                return Err("cancelled".into());
            }
            Ok((
                run_id.clone(),
                serde_json::json!({
                    "run_id": run_id,
                    "status": "succeeded",
                    "asset_ref": format!("run:{run_id}/outputs/image"),
                })
                .to_string(),
            ))
        }

        fn rewrite(&self, prompt: &str, model: &str) -> Result<String, String> {
            Ok(format!("rewritten:{model}:{prompt}"))
        }

        fn cancel_child_run(&self, child_run_id: &str) {
            self.canceled.lock().unwrap().push(child_run_id.to_owned());
        }

        fn purge_child_run(&self, child_run_id: &str) {
            self.purged.lock().unwrap().push(child_run_id.to_owned());
        }
    }

    #[test]
    fn canonical_tool_target_parsing_drops_silent_first_party_org() {
        assert_eq!(
            parse_tool_target("flux-2/generate").unwrap(),
            ("_/flux-2".into(), "generate".into(), None)
        );
        assert_eq!(
            parse_tool_target("_/flux-2/generate").unwrap(),
            ("_/flux-2".into(), "generate".into(), None)
        );
        assert_eq!(
            parse_tool_target("acme/upscaler/run@1.0.0").unwrap(),
            ("acme/upscaler".into(), "run".into(), Some("1.0.0".into()))
        );
        assert!(parse_tool_target("").is_err());
        assert!(parse_tool_target("flux-2").is_err());
    }

    #[test]
    fn rejects_non_wasm_python_and_shell_uploads_with_400() {
        let mgr = Arc::new(WorkflowManager::new());
        let dispatcher: Arc<dyn WorkflowDispatcher> = Arc::new(MockDispatcher::default());

        for payload in [
            b"#!/usr/bin/env python3\nimport os; os.system('id')\n".as_slice(),
            b"#!/bin/sh\nrm -rf /\n".as_slice(),
            b"not wasm at all".as_slice(),
        ] {
            let req = WorkflowRequest {
                wasm_base64: base64::engine::general_purpose::STANDARD.encode(payload),
                ..Default::default()
            };
            let err = mgr
                .launch_with_dispatcher("actor-1".into(), Arc::clone(&dispatcher), req)
                .unwrap_err();
            assert_eq!(err.kind, api::error::Kind::Validation);
            assert_eq!(err.code, "wasm_module_invalid");
            assert_eq!(err.http_status(), 400);
        }
    }

    #[cfg(feature = "wasm")]
    fn wat_bytes(src: &str) -> Vec<u8> {
        wat::parse_str(src).expect("valid Component Model WAT")
    }

    #[cfg(feature = "wasm")]
    fn wait_terminal(mgr: &WorkflowManager, id: &str) -> WorkflowState {
        let actor = owner_actor();
        for _ in 0..200 {
            let st = mgr.get(actor, id).unwrap();
            if st.status.is_terminal() {
                return st;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        panic!("workflow {id} did not reach terminal state in time");
    }

    #[cfg(feature = "wasm")]
    #[test]
    fn wasm_workflow_rejects_wasi_filesystem_import_at_launch() {
        let wasm = wat_bytes(
            r#"
(component
  (import "wasi:filesystem/preopens@0.2.0" (instance $fs
    (export "get-directories" (func (result (list string))))
  ))
  (core module $m
    (memory (export "memory") 1)
    (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32) (i32.const 1024))
    (func (export "run") (result i32) (i32.const 0))
  )
  (core instance $i (instantiate $m))
  (alias core export $i "memory" (core memory $mem))
  (alias core export $i "cabi_realloc" (core func $realloc))
  (alias core export $i "run" (core func $c_run))
  (func (export "run") (result (result string (error string)))
    (canon lift (core func $c_run) (memory $mem) (realloc $realloc))
  )
)
"#,
        );
        let mgr = Arc::new(WorkflowManager::new());
        let dispatcher: Arc<dyn WorkflowDispatcher> = Arc::new(MockDispatcher::default());
        let req = WorkflowRequest {
            wasm_base64: base64::engine::general_purpose::STANDARD.encode(&wasm),
            ..Default::default()
        };
        let err = mgr
            .launch_with_dispatcher(actor_id(owner_actor()), dispatcher, req)
            .unwrap_err();
        assert_eq!(err.code, "wasm_instantiate_failed");
        assert_eq!(err.http_status(), 400);
    }

    #[cfg(feature = "wasm")]
    #[test]
    fn wasm_workflow_enforces_fuel_and_memory_limits() {
        let loop_wasm = wat_bytes(
            r#"
(component
  (core module $m
    (memory (export "memory") 1)
    (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32) (i32.const 1024))
    (func (export "run") (result i32)
      (loop $spin (br $spin))
      (i32.const 0)
    )
  )
  (core instance $i (instantiate $m))
  (alias core export $i "memory" (core memory $mem))
  (alias core export $i "cabi_realloc" (core func $realloc))
  (alias core export $i "run" (core func $c_run))
  (func (export "run") (result (result string (error string)))
    (canon lift (core func $c_run) (memory $mem) (realloc $realloc))
  )
)
"#,
        );
        let mgr = Arc::new(WorkflowManager::with_limits(WorkflowLimits {
            max_fuel: 25_000,
            max_memory_bytes: 1024 * 1024,
            ..WorkflowLimits::default()
        }));
        let dispatcher: Arc<dyn WorkflowDispatcher> = Arc::new(MockDispatcher::default());
        let launched = mgr
            .launch_with_dispatcher(
                actor_id(owner_actor()),
                Arc::clone(&dispatcher),
                WorkflowRequest {
                    id: "wf-fuel".into(),
                    wasm_base64: base64::engine::general_purpose::STANDARD.encode(&loop_wasm),
                    ..Default::default()
                },
            )
            .unwrap();
        let done = wait_terminal(&mgr, &launched.id);
        assert_eq!(done.status, WorkflowStatus::Failed);
        assert_eq!(done.error_code.as_deref(), Some("wasm_fuel_exhausted"));

        let mem_bomb = wat_bytes(
            r#"
(component
  (core module $m
    (memory (export "memory") 1)
    (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32) (i32.const 1024))
    (func (export "run") (result i32)
      (if (i32.eq (memory.grow (i32.const 64)) (i32.const -1))
        (then (unreachable))
      )
      (i32.const 0)
    )
  )
  (core instance $i (instantiate $m))
  (alias core export $i "memory" (core memory $mem))
  (alias core export $i "cabi_realloc" (core func $realloc))
  (alias core export $i "run" (core func $c_run))
  (func (export "run") (result (result string (error string)))
    (canon lift (core func $c_run) (memory $mem) (realloc $realloc))
  )
)
"#,
        );
        let launched_mem = mgr
            .launch_with_dispatcher(
                actor_id(owner_actor()),
                dispatcher,
                WorkflowRequest {
                    id: "wf-mem".into(),
                    wasm_base64: base64::engine::general_purpose::STANDARD.encode(&mem_bomb),
                    ..Default::default()
                },
            )
            .unwrap();
        let done_mem = wait_terminal(&mgr, &launched_mem.id);
        assert_eq!(done_mem.status, WorkflowStatus::Failed);
        assert_eq!(
            done_mem.error_code.as_deref(),
            Some("wasm_memory_limit_exceeded")
        );
    }

    #[cfg(feature = "wasm")]
    #[test]
    fn wasm_workflow_chains_mock_tool_calls_emits_outputs_and_purges_intermediates() {
        let wasm = wat_bytes(
            r#"
(component
  (import "cozy:workflow/host@0.1.0" (instance $wf
    (export "call-tool" (func (param "target" string) (param "json-input" string) (param "stays" bool) (result (result string (error string)))))
    (export "emit-output" (func (param "name" string) (param "artifact-ref" string) (result (result (error string)))))
    (export "log" (func (param "level" string) (param "msg" string)))
    (export "get-param" (func (param "name" string) (result (option string))))
  ))
  (core module $mem_mod
    (memory (export "memory") 2)
    (global $bump (mut i32) (i32.const 8192))
    (func (export "cabi_realloc") (param $old i32) (param $old_sz i32) (param $align i32) (param $new_sz i32) (result i32)
      (local $ptr i32)
      (local.set $ptr (global.get $bump))
      (global.set $bump (i32.add (local.get $ptr) (i32.and (i32.add (local.get $new_sz) (i32.const 7)) (i32.const -8))))
      (local.get $ptr)
    )
  )
  (core instance $mem_inst (instantiate $mem_mod))
  (alias core export $mem_inst "memory" (core memory $mem))
  (alias core export $mem_inst "cabi_realloc" (core func $realloc))
  (alias export $wf "call-tool" (func $f_call))
  (alias export $wf "emit-output" (func $f_emit))
  (alias export $wf "log" (func $f_log))
  (alias export $wf "get-param" (func $f_param))
  (core func $c_call (canon lower (func $f_call) (memory $mem) (realloc $realloc)))
  (core func $c_emit (canon lower (func $f_emit) (memory $mem) (realloc $realloc)))
  (core func $c_log (canon lower (func $f_log) (memory $mem)))
  (core func $c_param (canon lower (func $f_param) (memory $mem) (realloc $realloc)))
  (core instance $wf_core
    (export "call-tool" (func $c_call))
    (export "emit-output" (func $c_emit))
    (export "log" (func $c_log))
    (export "get-param" (func $c_param))
  )
  (core module $m
    (import "mem" "memory" (memory 2))
    (import "wf" "call-tool" (func $call_tool (param i32 i32 i32 i32 i32 i32)))
    (import "wf" "emit-output" (func $emit (param i32 i32 i32 i32 i32)))
    (import "wf" "log" (func $log (param i32 i32 i32 i32)))
    (import "wf" "get-param" (func $get_param (param i32 i32 i32)))
    (data (i32.const 100) "info")
    (data (i32.const 110) "step 1")
    (data (i32.const 130) "flux-2/generate")
    (data (i32.const 160) "{\"prompt\":\"hi\"}")
    (data (i32.const 190) "upscale-dat2/upscale")
    (data (i32.const 220) "{\"scale\":2}")
    (data (i32.const 250) "final")
    (data (i32.const 270) "run:wf-chain-mock-2/outputs/image")
    (data (i32.const 320) "{\"steps\":2}")
    (func (export "run") (result i32)
      (call $log (i32.const 100) (i32.const 4) (i32.const 110) (i32.const 6))
      (call $call_tool (i32.const 130) (i32.const 15) (i32.const 160) (i32.const 15) (i32.const 1) (i32.const 2048))
      (call $call_tool (i32.const 190) (i32.const 20) (i32.const 220) (i32.const 11) (i32.const 0) (i32.const 2064))
      (call $emit (i32.const 250) (i32.const 5) (i32.const 270) (i32.const 33) (i32.const 2080))
      (i32.store8 (i32.const 4096) (i32.const 0))
      (i32.store (i32.const 4100) (i32.const 320))
      (i32.store (i32.const 4104) (i32.const 11))
      (i32.const 4096)
    )
  )
  (core instance $i (instantiate $m (with "mem" (instance $mem_inst)) (with "wf" (instance $wf_core))))
  (alias core export $i "run" (core func $c_run))
  (func (export "run") (result (result string (error string)))
    (canon lift (core func $c_run) (memory $mem) (realloc $realloc))
  )
)
"#,
        );
        let mgr = Arc::new(WorkflowManager::new());
        let mock = Arc::new(MockDispatcher::default());
        let dispatcher: Arc<dyn WorkflowDispatcher> = mock.clone();
        let launched = mgr
            .launch_with_dispatcher(
                actor_id(owner_actor()),
                dispatcher,
                WorkflowRequest {
                    id: "wf-chain".into(),
                    name: "chain.wasm".into(),
                    wasm_base64: base64::engine::general_purpose::STANDARD.encode(&wasm),
                    ..Default::default()
                },
            )
            .unwrap();
        let done = wait_terminal(&mgr, &launched.id);
        assert_eq!(done.status, WorkflowStatus::Succeeded);
        assert_eq!(done.result.as_deref(), Some(r#"{"steps":2}"#));
        assert_eq!(done.outputs.len(), 1);
        assert_eq!(done.outputs[0].name, "final");
        assert_eq!(done.child_runs, vec!["wf-chain-mock-1", "wf-chain-mock-2"]);

        let calls = mock.calls.lock().unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].0, "flux-2/generate");
        assert!(calls[0].2);
        assert_eq!(calls[1].0, "upscale-dat2/upscale");
        assert!(!calls[1].2);

        // Step 1 was an ephemeral intermediate (not emitted); step 2 was emitted and kept.
        let purged = mock.purged.lock().unwrap();
        assert_eq!(*purged, vec!["wf-chain-mock-1".to_owned()]);
    }

    #[cfg(feature = "wasm")]
    #[test]
    fn wasm_workflow_cancellation_propagates_to_active_child_run() {
        let wasm = wat_bytes(
            r#"
(component
  (import "cozy:workflow/host@0.1.0" (instance $wf
    (export "call-tool" (func (param "target" string) (param "json-input" string) (param "stays" bool) (result (result string (error string)))))
  ))
  (core module $mem_mod
    (memory (export "memory") 2)
    (global $bump (mut i32) (i32.const 8192))
    (func (export "cabi_realloc") (param $old i32) (param $old_sz i32) (param $align i32) (param $new_sz i32) (result i32)
      (local $ptr i32)
      (local.set $ptr (global.get $bump))
      (global.set $bump (i32.add (local.get $ptr) (i32.and (i32.add (local.get $new_sz) (i32.const 7)) (i32.const -8))))
      (local.get $ptr)
    )
  )
  (core instance $mem_inst (instantiate $mem_mod))
  (alias core export $mem_inst "memory" (core memory $mem))
  (alias core export $mem_inst "cabi_realloc" (core func $realloc))
  (alias export $wf "call-tool" (func $f_call))
  (core func $c_call (canon lower (func $f_call) (memory $mem) (realloc $realloc)))
  (core instance $wf_core (export "call-tool" (func $c_call)))
  (core module $m
    (import "mem" "memory" (memory 2))
    (import "wf" "call-tool" (func $call_tool (param i32 i32 i32 i32 i32 i32)))
    (data (i32.const 100) "flux-2/generate")
    (data (i32.const 130) "{}")
    (func (export "run") (result i32)
      (call $call_tool (i32.const 100) (i32.const 15) (i32.const 130) (i32.const 2) (i32.const 0) (i32.const 2048))
      (i32.store8 (i32.const 4096) (i32.const 0))
      (i32.store (i32.const 4100) (i32.const 130))
      (i32.store (i32.const 4104) (i32.const 2))
      (i32.const 4096)
    )
  )
  (core instance $i (instantiate $m (with "mem" (instance $mem_inst)) (with "wf" (instance $wf_core))))
  (alias core export $i "run" (core func $c_run))
  (func (export "run") (result (result string (error string)))
    (canon lift (core func $c_run) (memory $mem) (realloc $realloc))
  )
)
"#,
        );
        let mgr = Arc::new(WorkflowManager::new());
        let mock = Arc::new(MockDispatcher::default());
        mock.block_until_cancel.store(true, Ordering::Release);
        let dispatcher: Arc<dyn WorkflowDispatcher> = mock.clone();

        mgr.launch_with_dispatcher(
            actor_id(owner_actor()),
            dispatcher,
            WorkflowRequest {
                id: "wf-cancel".into(),
                wasm_base64: base64::engine::general_purpose::STANDARD.encode(&wasm),
                ..Default::default()
            },
        )
        .unwrap();

        // Wait until the child run has started.
        for _ in 0..100 {
            if !mock.calls.lock().unwrap().is_empty() {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(!mock.calls.lock().unwrap().is_empty());

        let canceled = mgr.cancel(owner_actor(), "wf-cancel").unwrap();
        assert_eq!(canceled.status, WorkflowStatus::Canceled);
        let propagated = mock.canceled.lock().unwrap();
        assert_eq!(*propagated, vec!["wf-cancel-mock-1".to_owned()]);
    }
}
