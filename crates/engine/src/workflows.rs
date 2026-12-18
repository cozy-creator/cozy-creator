//! Detached sandboxed `.wasm` workflow execution (`WORKFLOWS_V1`, `#4590`).
//!
//! Owner decision (2026-12-15):
//! - Strictly two execution paths: local HTTP/2 scripts OR compiled sandboxed `.wasm` sent to a
//!   machine for detached execution. Raw `.py`/`.sh` host `exec` is never accepted.
//! - Zero WASI capabilities (`wasi:filesystem/*`, `wasi:sockets/*`, `wasi:cli/*`, etc. are refused
//!   at `instantiate_pre` link time).
//! - Strict memory (`ResourceLimiter`), deterministic fuel, and epoch interruption limits.
//! - Native-speed `cozy:media/ops@0.1.0` backed by `strassen-media` with pre-decode header bounds.
//! - Local 0ms-hop `call-tool` dispatch into Engine's own `Runs` service, RAM-only SSE event ring
//!   buffer (zero workflow logs persisted to disk), cooperative cancellation & timeout propagating
//!   to active child runs, and zero-trace child-run cleanup on exit.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use api::error::{Error, Kind};
use api::machine as v1;
use api::workflow::{
    decode_workflow_wasm, validate_workflow_id, WorkflowEvent, WorkflowEventKind, WorkflowList,
    WorkflowOutput, WorkflowRequest, WorkflowState, WorkflowStatus,
};
use futures_util::Stream;
use strassen_media::{
    decode_webp_lossless_header, decode_webp_lossless_rgba, encode_png_rgb, encode_ppm_rgb,
    encode_webp_rgb, resize_bilinear_rgb8, resize_lanczos3_rgb8, try_decode_ppm_p6,
    try_decode_wav_stereo_f32, RoundingMode,
};
use tokio::sync::broadcast;

use crate::api::auth::VerifiedActor;
use crate::machine::lifecycle::Admission;
use crate::runs::{actor_id, Log as RunLog, OutputSnapshot, Runs};

/// Maximum retained recent workflows in RAM.
const MAX_RETAINED_WORKFLOWS: usize = 256;
/// Maximum RAM-only SSE events buffered per workflow.
const MAX_EVENTS_PER_WORKFLOW: usize = 4096;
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
#[cfg_attr(not(feature = "wasm"), allow(dead_code))]
const MAX_RESULT_JSON_BYTES: usize = 16 * 1024 * 1024;
/// Maximum single log message length (16 KiB).
#[cfg_attr(not(feature = "wasm"), allow(dead_code))]
const MAX_LOG_BYTES: usize = 16 * 1024;
/// Bounded wait for a cancelled child run to settle before purging its artifacts.
const CHILD_PURGE_WAIT_TIMEOUT: Duration = Duration::from_secs(10);
/// Maximum live opaque media handles per workflow store.
#[cfg_attr(not(feature = "wasm"), allow(dead_code))]
const MAX_MEDIA_HANDLES: usize = 64;
/// Maximum single decoded media buffer (32 MiB).
#[cfg_attr(not(feature = "wasm"), allow(dead_code))]
const MAX_MEDIA_BUFFER_BYTES: usize = 32 * 1024 * 1024;
/// Maximum total decoded media buffers per workflow store (128 MiB).
#[cfg_attr(not(feature = "wasm"), allow(dead_code))]
const MAX_TOTAL_MEDIA_BYTES: usize = 128 * 1024 * 1024;
/// Maximum image width/height in `cozy:media/ops`.
#[cfg_attr(not(feature = "wasm"), allow(dead_code))]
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
    let parsed = api::target::Published::parse(trimmed).map_err(|e| e.into_message())?;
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

/// Sandbox resource caps for a detached workflow execution.
#[derive(Clone, Debug)]
#[cfg_attr(not(feature = "wasm"), allow(dead_code))]
pub(crate) struct WorkflowLimits {
    pub(crate) max_memory_bytes: usize,
    pub(crate) max_fuel: u64,
    pub(crate) max_table_elements: usize,
    pub(crate) max_tool_calls: u32,
    pub(crate) max_outputs: usize,
    pub(crate) max_retained_workflows: usize,
}

impl Default for WorkflowLimits {
    fn default() -> Self {
        Self {
            max_memory_bytes: DEFAULT_MAX_MEMORY_BYTES,
            max_fuel: DEFAULT_MAX_FUEL,
            max_table_elements: DEFAULT_MAX_TABLE_ELEMENTS,
            max_tool_calls: DEFAULT_MAX_TOOL_CALLS,
            max_outputs: DEFAULT_MAX_OUTPUTS,
            max_retained_workflows: MAX_RETAINED_WORKFLOWS,
        }
    }
}

/// Host dispatch backend invoked by a running workflow for `call-tool`, `rewrite`, `guide`,
/// `discover`, `emit-output` validation, and child-run cancellation/cleanup.
pub(crate) trait WorkflowDispatcher: Send + Sync {
    #[allow(clippy::too_many_arguments)]
    fn call_tool(
        &self,
        workflow_id: &str,
        step_index: u32,
        target: &str,
        json_input: &str,
        stays: bool,
        prior_child_runs: &[String],
        cancel_flag: &AtomicBool,
        timed_out: &AtomicBool,
        on_starting: &dyn Fn(&str) -> Result<(), String>,
    ) -> Result<(String, String), String>;

    fn normalize_emitted_ref(
        &self,
        child_runs: &[String],
        artifact_ref: &str,
    ) -> Result<String, String> {
        let parsed = parse_emitted_workflow_ref(child_runs, artifact_ref)?.ok_or_else(|| {
            format!(
                "emit-output requires run:<child_id>/outputs/<name> or artifact:sha256:<hex>, got {artifact_ref:?}"
            )
        })?;
        match parsed {
            ParsedWorkflowRef::RunOutput {
                child_id,
                output,
                index,
            } => {
                if !child_runs.iter().any(|c| c == &child_id) {
                    return Err(format!(
                        "emit-output references run {child_id:?}, which does not belong to this workflow"
                    ));
                }
                Ok(canonical_run_output_ref(
                    &child_id,
                    &output,
                    index.unwrap_or(0),
                ))
            }
            ParsedWorkflowRef::ArtifactDigest { hex, .. } => Ok(format!("artifact:sha256:{hex}")),
            ParsedWorkflowRef::AttemptRef(raw) => Err(format!(
                "emit-output cannot use executor-internal spool ref {raw:?}; emit outputs[i].asset_ref (run:<child_id>/outputs/<name>) or artifact:sha256:<hex>"
            )),
        }
    }

    fn pin_initial_inputs(&self, _inputs: &BTreeMap<String, String>) {}

    fn pin_emitted_outputs(&self, _emitted_refs: &[String]) {}

    fn release_pin_leases(&self) {}

    fn release_all_leases(&self) {}

    fn child_digest_emitted(&self, _child_run_id: &str, _emitted_refs: &[String]) -> bool {
        false
    }

    fn output_media_type_hint(&self, _digest: &str) -> Option<String> {
        None
    }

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
                        || g.family.to_ascii_lowercase().contains(q)
                        || g.summary.to_ascii_lowercase().contains(q)
                }
            })
            .map(|g| {
                serde_json::json!({
                    "lineage": g.lineage,
                    "family": g.family,
                    "summary": g.summary,
                })
            })
            .collect();
        Ok(serde_json::json!({ "models": guides }).to_string())
    }

    fn cancel_child_run(&self, child_run_id: &str);

    fn purge_child_run(&self, child_run_id: &str);
}

#[derive(Clone, Debug)]
struct ChildOutputMeta {
    child_id: String,
    output: String,
    index: Option<u32>,
    media_type: String,
}

#[derive(Default)]
struct WorkflowOutputIndex {
    /// `(child_id, output, index)` -> recorded metadata.
    by_output: HashMap<(String, String, Option<u32>), ChildOutputMeta>,
    /// `sha256:<hex>` -> `(media_type, producing child_ids)`.
    by_digest: HashMap<String, (String, BTreeSet<String>)>,
    /// `attempt:<req>/<kind>/<idx>` -> `ChildOutputMeta` from child result bindings.
    by_attempt_ref: HashMap<String, ChildOutputMeta>,
}

/// Real Engine dispatcher executing `call-tool` locally at 0ms hop latency against `Arc<Runs>`.
struct EngineRunsDispatcher {
    runs: Arc<Runs>,
    actor: VerifiedActor,
    workflow_id: String,
    lease_nonce: String,
    output_index: Mutex<WorkflowOutputIndex>,
    /// Active workflow-lifetime leases protecting inputs & intermediates until completion.
    pin_leases: Mutex<HashMap<String, String>>,
    /// Emitted final output leases retained until explicit release or eviction.
    out_leases: Mutex<HashMap<String, String>>,
}

impl EngineRunsDispatcher {
    fn new(
        runs: Arc<Runs>,
        actor: VerifiedActor,
        workflow_id: String,
    ) -> Self {
        Self {
            runs,
            actor,
            workflow_id,
            lease_nonce: crate::uuid::simple()[..8].to_owned(),
            output_index: Mutex::new(WorkflowOutputIndex::default()),
            pin_leases: Mutex::new(HashMap::new()),
            out_leases: Mutex::new(HashMap::new()),
        }
    }

    fn actor_lease_key(&self) -> String {
        crate::private_io::resource_key(&actor_id(self.actor))
    }

    fn pin_lease_in(
        &self,
        leases: &Mutex<HashMap<String, String>>,
        kind: &str,
        hex: &str,
        length: u64,
    ) {
        if !self.runs.service.engine.is_zero_trace() {
            return;
        }
        if leases
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(hex)
        {
            return;
        }
        let actor_key = self.actor_lease_key();
        let lease_id = format!("wf-{kind}:{}:{}:{hex}", self.workflow_id, self.lease_nonce);
        let now = now_ms();
        // Owner decision (2026-12-16): No TTL lease expiry clocks; workflow pins are explicitly
        // released when the workflow settles so settled intermediates become evictable under disk pressure.
        let exp = i64::MAX;
        let object = tensorfs::format::ObjectRef {
            sha256: hex.to_owned(),
            length,
        };
        let created = {
            let _custody = self.runs.objects.guard();
            self.runs
                .service
                .engine
                .with_journal(|j| j.create_artifact_lease(&lease_id, &actor_key, &object, exp, now))
        };
        match created {
            Ok(_) => {
                leases
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(hex.to_owned(), lease_id);
                crate::reclaim::wake_all();
            }
            Err(err) => {
                tracing::warn!(
                    workflow = %self.workflow_id,
                    sha256 = %hex,
                    "workflow {kind} lease failed: {err}"
                );
            }
        }
    }

    fn pin_active_object(&self, hex: &str, length: u64) {
        self.pin_lease_in(&self.pin_leases, "pin", hex, length);
    }

    fn pin_final_object(&self, hex: &str, length: u64) {
        self.pin_lease_in(&self.out_leases, "out", hex, length);
    }

    fn release_lease_map(&self, leases: &Mutex<HashMap<String, String>>) {
        let ids: Vec<String> = leases
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .drain()
            .map(|(_, id)| id)
            .collect();
        if !self.runs.service.engine.is_zero_trace() || ids.is_empty() {
            return;
        }
        let actor_key = self.actor_lease_key();
        for lease_id in ids {
            if let Err(err) = self
                .runs
                .service
                .engine
                .release_artifact_lease(&actor_key, &lease_id)
            {
                tracing::warn!(
                    workflow = %self.workflow_id,
                    lease_id = %lease_id,
                    "workflow lease release failed: {err}"
                );
            }
        }
    }

    fn record_child_outputs(
        &self,
        child_id: &str,
        result_val: &serde_json::Value,
        outputs: &[v1::Product],
    ) {
        let mut index = self.output_index.lock().unwrap_or_else(|e| e.into_inner());
        for p in outputs {
            if p.checkpoint.is_some() || p.digest.is_empty() {
                continue;
            }
            let idx_opt = (p.index > 0).then_some(p.index);
            let meta = ChildOutputMeta {
                child_id: child_id.to_owned(),
                output: p.output.clone(),
                index: idx_opt,
                media_type: p.media_type.clone(),
            };
            index
                .by_output
                .insert((child_id.to_owned(), p.output.clone(), idx_opt), meta);
            let entry = index
                .by_digest
                .entry(p.digest.clone())
                .or_insert_with(|| (p.media_type.clone(), BTreeSet::new()));
            if entry.0.is_empty() && !p.media_type.is_empty() {
                entry.0 = p.media_type.clone();
            }
            entry.1.insert(child_id.to_owned());
        }
        collect_attempt_bindings(child_id, result_val, outputs, &mut index);
    }

    fn open_child_output_as_input(
        &self,
        child_id: &str,
        output: &str,
        index: Option<u32>,
    ) -> Result<ResolvedToolInput, String> {
        let snap = self
            .runs
            .open_output(self.actor, child_id, output, index)
            .map_err(|e| {
                format!(
                    "call-tool output ref {} failed ({}): {}",
                    canonical_run_output_ref(child_id, output, index.unwrap_or(0)),
                    e.code,
                    e.message
                )
            })?;
        let digest = snap.sha256.ok_or_else(|| {
            format!(
                "call-tool output ref {} has not finalized yet",
                canonical_run_output_ref(child_id, output, index.unwrap_or(0))
            )
        })?;
        let owner = actor_id(self.actor);
        let held = self
            .runs
            .objects
            .stat(&owner, &digest)
            .map_err(|e| format!("call-tool object lookup failed: {e}"))?;
        if held.is_none() {
            return Err(format!(
                "call-tool output ref {} ({digest}) is not held in machine object storage",
                canonical_run_output_ref(child_id, output, index.unwrap_or(0))
            ));
        }
        let media_type = if !snap.media_type.trim().is_empty() {
            snap.media_type
        } else {
            self.output_index
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .by_output
                .get(&(child_id.to_owned(), output.to_owned(), index))
                .map(|m| m.media_type.clone())
                .unwrap_or_else(|| "application/octet-stream".to_owned())
        };
        Ok(ResolvedToolInput {
            digest,
            length: snap.length,
            media_type,
        })
    }

    fn resolve_tool_input(
        &self,
        prior_child_runs: &[String],
        parsed: &ParsedWorkflowRef,
    ) -> Result<ResolvedToolInput, String> {
        match parsed {
            ParsedWorkflowRef::RunOutput {
                child_id,
                output,
                index,
            } => {
                if !prior_child_runs.iter().any(|c| c == child_id) {
                    return Err(format!(
                        "call-tool input references run {child_id:?}, which does not belong to this workflow"
                    ));
                }
                self.open_child_output_as_input(child_id, output, *index)
            }
            ParsedWorkflowRef::ArtifactDigest { hex, digest } => {
                let hint = self
                    .output_index
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .by_digest
                    .get(digest)
                    .map(|(mt, _)| mt.clone());
                let snap = self
                    .runs
                    .open_object_snapshot(&actor_id(self.actor), hex, hint.as_deref())
                    .map_err(|e| {
                        format!(
                            "call-tool input artifact:{digest} is not accessible ({}): {}",
                            e.code, e.message
                        )
                    })?;
                Ok(ResolvedToolInput {
                    digest: digest.clone(),
                    length: snap.length,
                    media_type: snap.media_type,
                })
            }
            ParsedWorkflowRef::AttemptRef(attempt_ref) => {
                let meta = self
                    .output_index
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .by_attempt_ref
                    .get(attempt_ref)
                    .cloned();
                let Some(meta) = meta else {
                    return Err(format!(
                        "call-tool cannot resolve unknown spool ref {attempt_ref:?}; pass outputs[i].asset_ref (run:<child_id>/outputs/<name>) or artifact:sha256:<hex>"
                    ));
                };
                if !prior_child_runs.iter().any(|c| c == &meta.child_id) {
                    return Err(format!(
                        "call-tool spool ref {attempt_ref:?} belongs to another workflow"
                    ));
                }
                self.open_child_output_as_input(&meta.child_id, &meta.output, meta.index)
            }
        }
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
        prior_child_runs: &[String],
        cancel_flag: &AtomicBool,
        timed_out: &AtomicBool,
        on_starting: &dyn Fn(&str) -> Result<(), String>,
    ) -> Result<(String, String), String> {
        if cancel_flag.load(Ordering::Acquire) {
            return Err("cancelled: workflow cancelled before call-tool".into());
        }
        if timed_out.load(Ordering::Acquire) {
            return Err("workflow_timeout: workflow deadline exceeded before call-tool".into());
        }
        let (package, entrypoint, release) = parse_tool_target(target)?;
        let (payload, resolved_inputs) = if json_input.trim().is_empty() {
            (None, Vec::new())
        } else {
            let mut value: serde_json::Value = serde_json::from_str(json_input)
                .map_err(|e| format!("call-tool json-input is not valid JSON: {e}"))?;
            let resolved_inputs = resolve_json_inputs(&mut value, &|parsed| {
                self.resolve_tool_input(prior_child_runs, parsed)
            })?;
            let rewritten = if resolved_inputs.is_empty() {
                json_input.to_owned()
            } else {
                serde_json::to_string(&value)
                    .map_err(|e| format!("call-tool json-input serialization failed: {e}"))?
            };
            let json = v1::Json::parse(rewritten)
                .map_err(|e| format!("call-tool json-input is not valid JSON: {e}"))?;
            (Some(json), resolved_inputs)
        };
        for input in &resolved_inputs {
            if let Some(hex) = parse_sha256_hex(&input.digest) {
                self.pin_active_object(hex, input.length);
            }
        }
        let child_id = format!(
            "{workflow_id}-step-{step_index}-{}",
            &crate::uuid::simple()[..8]
        );
        // Pre-register `child_id` BEFORE `accept()` so a concurrent cancel/timeout cannot miss it.
        on_starting(&child_id)?;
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
                inputs: resolved_inputs,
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

        let mut log = RunLog::default();
        loop {
            if cancel_flag.load(Ordering::Acquire) {
                let _ = self.runs.cancel(self.actor, &child_id);
                return Err("cancelled: workflow cancelled while waiting on child run".into());
            }
            if timed_out.load(Ordering::Acquire) {
                let _ = self.runs.cancel(self.actor, &child_id);
                return Err(
                    "workflow_timeout: workflow timed out while waiting on child run".into(),
                );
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
                            self.record_child_outputs(&child_id, &result_val, &outcome.outputs);
                            for p in &outcome.outputs {
                                if p.checkpoint.is_none() {
                                    if let Some(hex) = parse_sha256_hex(&p.digest) {
                                        self.pin_active_object(hex, p.length);
                                    }
                                }
                            }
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
                                        "asset_ref": canonical_run_output_ref(&child_id, &p.output, p.index),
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

    fn normalize_emitted_ref(
        &self,
        child_runs: &[String],
        artifact_ref: &str,
    ) -> Result<String, String> {
        let parsed = parse_emitted_workflow_ref(child_runs, artifact_ref)?.ok_or_else(|| {
            format!(
                "emit-output requires run:<child_id>/outputs/<name> or artifact:sha256:<hex>, got {artifact_ref:?}"
            )
        })?;
        match parsed {
            ParsedWorkflowRef::RunOutput {
                child_id,
                output,
                index,
            } => {
                if !child_runs.iter().any(|c| c == &child_id) {
                    return Err(format!(
                        "emit-output references run {child_id:?}, which does not belong to this workflow"
                    ));
                }
                let snap = self
                    .runs
                    .open_output(self.actor, &child_id, &output, index)
                    .map_err(|e| format!("emit-output {}: {}", e.code, e.message))?;
                if let Some(digest) = snap.sha256 {
                    if let Some(hex) = parse_sha256_hex(&digest) {
                        self.pin_active_object(hex, snap.length);
                    }
                    let mut idx = self.output_index.lock().unwrap_or_else(|e| e.into_inner());
                    let entry = idx
                        .by_digest
                        .entry(digest)
                        .or_insert_with(|| (snap.media_type, BTreeSet::new()));
                    entry.1.insert(child_id.clone());
                }
                Ok(canonical_run_output_ref(
                    &child_id,
                    &output,
                    index.unwrap_or(0),
                ))
            }
            ParsedWorkflowRef::ArtifactDigest { hex, digest } => {
                let snap = self
                    .runs
                    .open_object_snapshot(&actor_id(self.actor), &hex, None)
                    .map_err(|e| format!("emit-output {}: {}", e.code, e.message))?;
                self.pin_active_object(&hex, snap.length);
                let mut idx = self.output_index.lock().unwrap_or_else(|e| e.into_inner());
                let entry = idx
                    .by_digest
                    .entry(digest)
                    .or_insert_with(|| (snap.media_type.clone(), BTreeSet::new()));
                if entry.0.is_empty() && !snap.media_type.is_empty() {
                    entry.0 = snap.media_type;
                }
                Ok(format!("artifact:sha256:{hex}"))
            }
            ParsedWorkflowRef::AttemptRef(raw) => {
                let meta = self
                    .output_index
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .by_attempt_ref
                    .get(&raw)
                    .cloned();
                let Some(meta) = meta else {
                    return Err(format!(
                        "emit-output cannot accept unknown or unauthorized spool ref {raw:?}; use outputs[i].asset_ref (run:<child_id>/outputs/<name>) or artifact:sha256:<hex>"
                    ));
                };
                if !child_runs.iter().any(|c| c == &meta.child_id) {
                    return Err(format!(
                        "emit-output spool ref {raw:?} belongs to another workflow"
                    ));
                }
                let snap = self
                    .runs
                    .open_output(self.actor, &meta.child_id, &meta.output, meta.index)
                    .map_err(|e| format!("emit-output {}: {}", e.code, e.message))?;
                if let Some(hex) = snap.sha256.as_deref().and_then(parse_sha256_hex) {
                    self.pin_active_object(hex, snap.length);
                }
                Ok(canonical_run_output_ref(
                    &meta.child_id,
                    &meta.output,
                    meta.index.unwrap_or(0),
                ))
            }
        }
    }

    fn pin_initial_inputs(&self, inputs: &BTreeMap<String, String>) {
        let owner = actor_id(self.actor);
        for raw in inputs.values() {
            if let Ok(Some(ParsedWorkflowRef::ArtifactDigest { hex, .. })) = parse_workflow_ref(raw)
            {
                if let Ok(snap) = self.runs.open_object_snapshot(&owner, &hex, None) {
                    self.pin_active_object(&hex, snap.length);
                }
            }
        }
    }

    fn pin_emitted_outputs(&self, emitted_refs: &[String]) {
        let owner = actor_id(self.actor);
        for raw in emitted_refs {
            let Ok(Some(parsed)) = parse_workflow_ref(raw) else {
                continue;
            };
            match parsed {
                ParsedWorkflowRef::RunOutput {
                    child_id,
                    output,
                    index,
                } => {
                    if let Ok(snap) = self.runs.open_output(self.actor, &child_id, &output, index) {
                        if let Some(hex) = snap.sha256.as_deref().and_then(parse_sha256_hex) {
                            self.pin_final_object(hex, snap.length);
                        }
                    }
                }
                ParsedWorkflowRef::ArtifactDigest { hex, .. } => {
                    if let Ok(snap) = self.runs.open_object_snapshot(&owner, &hex, None) {
                        self.pin_final_object(&hex, snap.length);
                    }
                }
                ParsedWorkflowRef::AttemptRef(_) => {}
            }
        }
    }

    fn release_pin_leases(&self) {
        self.release_lease_map(&self.pin_leases);
    }

    fn release_all_leases(&self) {
        self.release_lease_map(&self.out_leases);
        self.release_lease_map(&self.pin_leases);
    }

    fn child_digest_emitted(&self, child_run_id: &str, emitted_refs: &[String]) -> bool {
        let index = self.output_index.lock().unwrap_or_else(|e| e.into_inner());
        emitted_refs.iter().any(|raw| {
            let Ok(Some(ParsedWorkflowRef::ArtifactDigest { digest, .. })) =
                parse_workflow_ref(raw)
            else {
                return false;
            };
            index
                .by_digest
                .get(&digest)
                .is_some_and(|(_, producers)| producers.contains(child_run_id))
        })
    }

    fn output_media_type_hint(&self, digest: &str) -> Option<String> {
        let index = self.output_index.lock().unwrap_or_else(|e| e.into_inner());
        index
            .by_digest
            .get(digest)
            .map(|(mt, _)| mt.clone())
            .filter(|mt| !mt.is_empty())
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
        if !self.runs.service.engine.is_zero_trace() {
            return;
        }
        // Ensure the child run has reached a terminal state before calling `purge_artifacts`.
        let deadline = Instant::now() + CHILD_PURGE_WAIT_TIMEOUT;
        loop {
            match self.runs.state(self.actor, child_run_id) {
                Ok(st) => {
                    if matches!(st.state.as_str(), "succeeded" | "failed" | "canceled") {
                        break;
                    }
                    let _ = self.runs.cancel(self.actor, child_run_id);
                }
                Err(e) if e.kind == Kind::NotFound => return,
                Err(_) => break,
            }
            if Instant::now() >= deadline {
                break;
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        // Retry boundedly if custody finalization is still settling (409 conflict / busy).
        for attempt in 0..10u32 {
            match self.runs.purge_artifacts(self.actor, child_run_id) {
                Ok(()) => return,
                Err(e) if e.kind == Kind::NotFound => return,
                Err(e) if e.kind == Kind::Conflict && attempt < 9 => {
                    std::thread::sleep(Duration::from_millis(100));
                }
                Err(e) => {
                    tracing::warn!(
                        child_run = %child_run_id,
                        code = %e.code,
                        "workflow child run purge failed: {}",
                        e.message
                    );
                    return;
                }
            }
        }
    }
}

#[derive(Default)]
#[cfg_attr(not(feature = "wasm"), allow(dead_code))]
struct WatchdogSignal {
    canceled: bool,
    done: bool,
}

type WatchdogWake = Arc<(Mutex<WatchdogSignal>, Condvar)>;

fn new_watchdog_wake() -> WatchdogWake {
    Arc::new((Mutex::new(WatchdogSignal::default()), Condvar::new()))
}

/// Internal per-workflow RAM-only state and event ring buffer.
struct WorkflowRecord {
    owner_actor: String,
    vault_scope: Option<String>,
    state: WorkflowState,
    events: VecDeque<WorkflowEvent>,
    next_seq: u64,
    active_child_runs: Vec<String>,
    cancel_flag: Arc<AtomicBool>,
    cancel_wake: WatchdogWake,
    timed_out: Arc<AtomicBool>,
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

impl WorkflowStore {
    /// Evict the oldest terminal workflows until fewer than `max_retained` entries remain.
    /// Returns the evicted records so callers can purge child runs & release leases outside the
    /// store mutex, or `Err(())` if all `max_retained` slots are currently `Running`.
    fn evict_terminal_for_slot(
        &mut self,
        max_retained: usize,
    ) -> Result<Vec<Arc<Mutex<WorkflowRecord>>>, ()> {
        let cap = max_retained.max(1);
        let mut evicted = Vec::new();
        while self.records.len() >= cap {
            let pos = self.order.iter().position(|id| match self.records.get(id) {
                Some(entry) => {
                    let guard = entry.lock().unwrap_or_else(|e| e.into_inner());
                    guard.state.status.is_terminal()
                }
                None => true,
            });
            match pos {
                Some(idx) => {
                    if let Some(evicted_id) = self.order.remove(idx) {
                        if let Some(rec) = self.records.remove(&evicted_id) {
                            evicted.push(rec);
                        }
                    }
                }
                None => return Err(()),
            }
        }
        Ok(evicted)
    }
}

fn release_evicted_records(evicted: Vec<Arc<Mutex<WorkflowRecord>>>) {
    if evicted.is_empty() {
        return;
    }
    let work = move || {
        for rec in evicted {
            let (children, dispatcher, vault_scope) = {
                let guard = rec.lock().unwrap_or_else(|e| e.into_inner());
                (
                    guard.state.child_runs.clone(),
                    Arc::clone(&guard.dispatcher),
                    guard.vault_scope.clone(),
                )
            };
            crate::sealed_vault::within_optional_scope(vault_scope, || {
                for child_id in children {
                    dispatcher.purge_child_run(&child_id);
                }
                dispatcher.release_all_leases();
            });
        }
    };
    if let Ok(handle) = tokio::runtime::Handle::try_current() {
        handle.spawn_blocking(work);
    } else {
        let _ = std::thread::Builder::new()
            .name("cozy-wf-evict".into())
            .spawn(work);
    }
}

fn resolve_workflow_id(requested_id: &str) -> Result<String, Error> {
    let trimmed = requested_id.trim();
    if trimmed.is_empty() {
        Ok(format!("wf-{}", &crate::uuid::simple()[..16]))
    } else {
        validate_workflow_id(trimmed).map_err(|(code, msg)| Error::validation(code, msg))?;
        Ok(trimmed.to_owned())
    }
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

    /// Launch a detached `.wasm` workflow wired to Engine's own `Runs` service, holding
    /// `admission` alive for the full lifetime of the detached workflow.
    pub(crate) fn launch(
        self: &Arc<Self>,
        runs: Arc<Runs>,
        actor: VerifiedActor,
        mut request: WorkflowRequest,
        admission: Option<Admission>,
    ) -> Result<WorkflowState, Error> {
        let id = resolve_workflow_id(&request.id)?;
        request.id = id.clone();
        let dispatcher: Arc<dyn WorkflowDispatcher> =
            Arc::new(EngineRunsDispatcher::new(runs, actor, id));
        self.launch_with_dispatcher(actor_id(actor), dispatcher, request, admission)
    }

    /// Launch a detached `.wasm` workflow with a custom [`WorkflowDispatcher`] (also used by tests).
    pub(crate) fn launch_with_dispatcher(
        self: &Arc<Self>,
        owner_actor: String,
        dispatcher: Arc<dyn WorkflowDispatcher>,
        request: WorkflowRequest,
        admission: Option<Admission>,
    ) -> Result<WorkflowState, Error> {
        let (wasm_bytes, sha256) =
            decode_workflow_wasm(&request.wasm_base64, request.wasm_sha256.as_deref())
                .map_err(|(code, msg)| Error::validation(code, msg))?;

        let id = resolve_workflow_id(&request.id)?;

        // Compile and link-validate synchronously BEFORE spawning so bad or WASI-escaping
        // `.wasm` components fail immediately with 400.
        let compiled = runtime::CompiledWorkflow::from_bytes(&wasm_bytes, self.limits.clone())?;

        // Only enforce a wall-clock deadline when the caller explicitly passes `--timeout` (category b, cl-1376).
        let deadline = request
            .timeout_s
            .map(|s| Instant::now() + Duration::from_secs(s.max(1)));
        let params = stringify_params(&request.params);
        let inputs = request.inputs;
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let cancel_wake = new_watchdog_wake();
        let timed_out = Arc::new(AtomicBool::new(false));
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

        let vault_scope = crate::sealed_vault::current_scope();
        let (tx, _) = broadcast::channel(512);
        let mut rec = WorkflowRecord {
            owner_actor,
            vault_scope: vault_scope.clone(),
            state: state.clone(),
            events: VecDeque::new(),
            next_seq: 0,
            active_child_runs: Vec::new(),
            cancel_flag: Arc::clone(&cancel_flag),
            cancel_wake: Arc::clone(&cancel_wake),
            timed_out: Arc::clone(&timed_out),
            dispatcher: Arc::clone(&dispatcher),
            tx,
        };
        rec.push_event(WorkflowEventKind::Status {
            state: state.clone(),
        });
        let record = Arc::new(Mutex::new(rec));

        let evicted = {
            let mut store = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if store.records.contains_key(&id) {
                return Err(Error::conflict(
                    "workflow_id_conflict",
                    format!("workflow {id:?} already exists"),
                ));
            }
            let Ok(evicted) = store.evict_terminal_for_slot(self.limits.max_retained_workflows)
            else {
                return Err(Error::new(
                    Kind::Capacity,
                    "workflow_capacity_exceeded",
                    format!(
                        "maximum {} concurrent running workflows reached",
                        self.limits.max_retained_workflows
                    ),
                ));
            };
            store.order.push_back(id.clone());
            store.records.insert(id.clone(), Arc::clone(&record));
            evicted
        };
        release_evicted_records(evicted);
        dispatcher.pin_initial_inputs(&inputs);

        let id_bg = id.clone();
        let record_bg = Arc::clone(&record);
        let dispatcher_bg = Arc::clone(&dispatcher);
        let spawned = std::thread::Builder::new()
            .name(format!("cozy-wf-{id}"))
            .spawn(move || crate::sealed_vault::within_optional_scope(vault_scope, || {
                // Keep the rental/local `Lifecycle::Admission` lease alive until execution AND
                // child-run cleanup finish so a rental pod never idle-releases mid-workflow.
                let _admission = admission;
                let run_outcome = compiled.execute(
                    &id_bg,
                    params,
                    inputs,
                    Arc::clone(&cancel_flag),
                    Arc::clone(&cancel_wake),
                    Arc::clone(&timed_out),
                    deadline,
                    Arc::clone(&record_bg),
                    Arc::clone(&dispatcher_bg),
                );
                let finished_at_ms = now_ms();
                // Pin long-lived leases for emitted final outputs BEFORE publishing `Done` or
                // releasing workflow-lifetime pin leases, avoiding any zero-trace sweep gap.
                let emitted_for_lease: Option<Vec<String>> = if run_outcome.is_ok() {
                    let guard = record_bg.lock().unwrap_or_else(|e| e.into_inner());
                    if !guard.state.status.is_terminal() {
                        Some(
                            guard
                                .state
                                .outputs
                                .iter()
                                .map(|o| o.artifact_ref.clone())
                                .collect(),
                        )
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some(ref emitted) = emitted_for_lease {
                    dispatcher_bg.pin_emitted_outputs(emitted);
                }
                let (final_status, children_to_purge, emitted_refs) = {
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
                            Err(WorkflowRunError::TimedOut) => {
                                guard.state.status = WorkflowStatus::Failed;
                                guard.state.error_code = Some("workflow_timeout".into());
                                guard.state.error_message =
                                    Some("workflow execution timed out".into());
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
                    (guard.state.status, children, emitted)
                };
                // Zero-trace cleanup:
                // - On Failed or Canceled workflows, purge ALL child runs and release ALL leases.
                // - On Succeeded workflows, preserve only child runs referenced by an emitted output,
                //   purge superseded/intermediate child runs, then release active `wf-pin` leases
                //   while retaining `wf-out` leases until eviction or TTL.
                for child_id in children_to_purge {
                    let keep = final_status == WorkflowStatus::Succeeded
                        && (should_preserve_child_run(&child_id, &emitted_refs)
                            || dispatcher_bg.child_digest_emitted(&child_id, &emitted_refs));
                    if !keep {
                        dispatcher_bg.purge_child_run(&child_id);
                    }
                }
                if final_status == WorkflowStatus::Succeeded {
                    dispatcher_bg.release_pin_leases();
                } else {
                    dispatcher_bg.release_all_leases();
                }
            }));

        if let Err(e) = spawned {
            dispatcher.release_all_leases();
            let mut store = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            store.records.remove(&id);
            store.order.retain(|existing| existing != &id);
            return Err(Error::internal(
                "workflow_spawn_failed",
                format!("failed to spawn workflow thread: {e}"),
            ));
        }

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

    /// Cancel workflow `id` and propagate cancellation to every active child run.
    pub(crate) fn cancel(&self, actor: VerifiedActor, id: &str) -> Result<WorkflowState, Error> {
        let rec = self.lookup(actor, id)?;
        let (state, active_children, dispatcher, cancel_wake) = {
            let mut guard = rec.lock().unwrap_or_else(|e| e.into_inner());
            guard.cancel_flag.store(true, Ordering::Release);
            let cancel_wake = Arc::clone(&guard.cancel_wake);
            let active = guard.active_child_runs.clone();
            let dispatcher = Arc::clone(&guard.dispatcher);
            if !guard.state.status.is_terminal() {
                guard.state.status = WorkflowStatus::Canceled;
                guard.state.error_code = Some("cancelled".into());
                guard.state.error_message = Some("workflow cancelled".into());
                guard.state.finished_at_ms = Some(now_ms());
                let final_state = guard.state.clone();
                guard.push_event(WorkflowEventKind::Done { state: final_state });
            }
            (guard.state.clone(), active, dispatcher, cancel_wake)
        };
        {
            let mut sig = cancel_wake.0.lock().unwrap_or_else(|e| e.into_inner());
            sig.canceled = true;
            cancel_wake.1.notify_all();
        }
        for child_id in active_children {
            dispatcher.cancel_child_run(&child_id);
        }
        Ok(state)
    }

    /// Open emitted output `name` of workflow `id` visible to `actor`, returning its streamable snapshot.
    pub(crate) fn open_output(
        &self,
        runs: &Runs,
        actor: VerifiedActor,
        id: &str,
        name: &str,
    ) -> Result<OutputSnapshot, Error> {
        let rec = self.lookup(actor, id)?;
        let (owner_actor, status, child_runs, dispatcher, emitted_ref) = {
            let guard = rec.lock().unwrap_or_else(|e| e.into_inner());
            let found = guard
                .state
                .outputs
                .iter()
                .rev()
                .find(|o| o.name == name)
                .map(|o| o.artifact_ref.clone());
            (
                guard.owner_actor.clone(),
                guard.state.status,
                guard.state.child_runs.clone(),
                Arc::clone(&guard.dispatcher),
                found,
            )
        };
        let absent = || {
            Error::not_found(
                "workflow_output_not_found",
                format!("workflow {id:?} has no emitted output {name:?}"),
            )
        };
        if matches!(status, WorkflowStatus::Failed | WorkflowStatus::Canceled) {
            return Err(absent());
        }
        let artifact_ref = emitted_ref.ok_or_else(absent)?;
        let parsed = parse_workflow_ref(&artifact_ref)
            .map_err(|_| absent())?
            .ok_or_else(absent)?;
        match parsed {
            ParsedWorkflowRef::RunOutput {
                child_id,
                output,
                index,
            } => {
                if !child_runs.iter().any(|c| c == &child_id) {
                    return Err(absent());
                }
                runs.open_output(actor, &child_id, &output, index)
            }
            ParsedWorkflowRef::ArtifactDigest { hex, digest } => {
                let hint = dispatcher.output_media_type_hint(&digest);
                runs.open_object_snapshot(&owner_actor, &hex, hint.as_deref())
            }
            ParsedWorkflowRef::AttemptRef(_) => Err(absent()),
        }
    }
}

#[cfg_attr(not(feature = "wasm"), allow(dead_code))]
fn record_emitted_output(guard: &mut WorkflowRecord, name: String, normalized_ref: String) {
    if let Some(existing) = guard.state.outputs.iter_mut().find(|o| o.name == name) {
        existing.artifact_ref = normalized_ref.clone();
    } else {
        guard.state.outputs.push(WorkflowOutput {
            name: name.clone(),
            artifact_ref: normalized_ref.clone(),
        });
    }
    guard.push_event(WorkflowEventKind::Output {
        name,
        artifact_ref: normalized_ref,
    });
}

/// Exact prefix check deciding whether `child_id` is referenced by any emitted output ref.
fn should_preserve_child_run(child_id: &str, emitted_refs: &[String]) -> bool {
    let prefix = format!("run:{child_id}/outputs/");
    emitted_refs.iter().any(|r| r.starts_with(&prefix))
}

fn parse_sha256_hex(raw: &str) -> Option<&str> {
    let hex = raw.trim().strip_prefix("sha256:")?;
    if hex.len() == 64 && hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        Some(hex)
    } else {
        None
    }
}

fn canonical_run_output_ref(child_id: &str, output: &str, index: u32) -> String {
    if index > 0 {
        format!("run:{child_id}/outputs/{output}/{index}")
    } else {
        format!("run:{child_id}/outputs/{output}")
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum ParsedWorkflowRef {
    RunOutput {
        child_id: String,
        output: String,
        index: Option<u32>,
    },
    ArtifactDigest {
        hex: String,
        digest: String,
    },
    AttemptRef(String),
}

fn is_valid_ref_id(id: &str) -> bool {
    !id.is_empty()
        && !id.starts_with('.')
        && !id.contains("..")
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b':'))
}

fn parse_workflow_ref(raw: &str) -> Result<Option<ParsedWorkflowRef>, String> {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("run:") {
        if rest.chars().any(char::is_whitespace) {
            return Ok(None);
        }
        let parts: Vec<&str> = rest.split('/').collect();
        let (child_id, output, raw_index) = match parts.as_slice() {
            [child, "outputs", out]
                if is_valid_ref_id(child) && validate_output_name(out).is_ok() =>
            {
                (*child, *out, None)
            }
            [child, "outputs", out, idx]
                if is_valid_ref_id(child)
                    && validate_output_name(out).is_ok()
                    && !idx.is_empty()
                    && idx.bytes().all(|b| b.is_ascii_digit()) =>
            {
                let parsed = idx
                    .parse::<u32>()
                    .map_err(|_| format!("invalid run output index {idx:?} in {trimmed:?}"))?;
                (*child, *out, (parsed > 0).then_some(parsed))
            }
            _ => return Ok(None),
        };
        return Ok(Some(ParsedWorkflowRef::RunOutput {
            child_id: child_id.to_owned(),
            output: output.to_owned(),
            index: raw_index,
        }));
    }
    if let Some(rest) = trimmed.strip_prefix("artifact:") {
        if let Some(hex) = parse_sha256_hex(rest) {
            return Ok(Some(ParsedWorkflowRef::ArtifactDigest {
                hex: hex.to_owned(),
                digest: format!("sha256:{hex}"),
            }));
        }
        return Ok(None);
    }
    if let Some(rest) = trimmed.strip_prefix("attempt:") {
        if rest.chars().any(char::is_whitespace) {
            return Ok(None);
        }
        let parts: Vec<&str> = rest.split('/').collect();
        let structured = match parts.as_slice() {
            [req, "outputs", out] => is_valid_ref_id(req) && validate_output_name(out).is_ok(),
            [req, "outputs", out, idx] => {
                is_valid_ref_id(req)
                    && validate_output_name(out).is_ok()
                    && !idx.is_empty()
                    && idx.bytes().all(|b| b.is_ascii_digit())
            }
            [req, kind, idx] => {
                is_valid_ref_id(req)
                    && *kind != "outputs"
                    && validate_output_name(kind).is_ok()
                    && !idx.is_empty()
                    && idx.bytes().all(|b| b.is_ascii_digit())
            }
            _ => false,
        };
        if structured {
            return Ok(Some(ParsedWorkflowRef::AttemptRef(trimmed.to_owned())));
        }
        return Ok(None);
    }
    Ok(None)
}

fn parse_emitted_workflow_ref(
    child_runs: &[String],
    raw: &str,
) -> Result<Option<ParsedWorkflowRef>, String> {
    if let Some(parsed) = parse_workflow_ref(raw)? {
        return Ok(Some(parsed));
    }
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("run:") {
        if !rest.chars().any(char::is_whitespace) {
            let parts: Vec<&str> = rest.split('/').collect();
            match parts.as_slice() {
                [child, out]
                    if *out != "outputs"
                        && validate_output_name(out).is_ok()
                        && child_runs.iter().any(|c| c == child) =>
                {
                    return Ok(Some(ParsedWorkflowRef::RunOutput {
                        child_id: (*child).to_owned(),
                        output: (*out).to_owned(),
                        index: None,
                    }));
                }
                [child, out, idx]
                    if *out != "outputs"
                        && validate_output_name(out).is_ok()
                        && !idx.is_empty()
                        && idx.bytes().all(|b| b.is_ascii_digit())
                        && child_runs.iter().any(|c| c == child) =>
                {
                    let parsed = idx
                        .parse::<u32>()
                        .map_err(|_| format!("invalid run output index {idx:?} in {trimmed:?}"))?;
                    return Ok(Some(ParsedWorkflowRef::RunOutput {
                        child_id: (*child).to_owned(),
                        output: (*out).to_owned(),
                        index: (parsed > 0).then_some(parsed),
                    }));
                }
                _ => {}
            }
        }
    }
    Ok(None)
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ResolvedToolInput {
    digest: String,
    length: u64,
    media_type: String,
}

fn resolve_json_inputs(
    value: &mut serde_json::Value,
    resolver: &dyn Fn(&ParsedWorkflowRef) -> Result<ResolvedToolInput, String>,
) -> Result<Vec<v1::InputFile>, String> {
    fn walk(
        node: &mut serde_json::Value,
        path: &mut Vec<String>,
        order: u32,
        resolver: &dyn Fn(&ParsedWorkflowRef) -> Result<ResolvedToolInput, String>,
        out: &mut Vec<v1::InputFile>,
    ) -> Result<(), String> {
        match node {
            serde_json::Value::String(text) => {
                if let Some(parsed) = parse_workflow_ref(text)? {
                    let resolved = resolver(&parsed)?;
                    let field = if path.is_empty() {
                        "input".to_owned()
                    } else {
                        path.join(".")
                    };
                    out.push(v1::InputFile {
                        field,
                        digest: resolved.digest.clone(),
                        length: resolved.length,
                        media_type: resolved.media_type,
                        order,
                    });
                    *text = resolved.digest;
                }
                Ok(())
            }
            serde_json::Value::Array(items) => {
                for (idx, item) in items.iter_mut().enumerate() {
                    path.push(idx.to_string());
                    let item_order = u32::try_from(idx).unwrap_or(u32::MAX);
                    walk(item, path, item_order, resolver, out)?;
                    path.pop();
                }
                Ok(())
            }
            serde_json::Value::Object(map) => {
                for (key, item) in map.iter_mut() {
                    path.push(key.clone());
                    walk(item, path, order, resolver, out)?;
                    path.pop();
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    let mut inputs = Vec::new();
    walk(value, &mut Vec::new(), 0, resolver, &mut inputs)?;
    Ok(inputs)
}

fn collect_attempt_bindings(
    child_id: &str,
    node: &serde_json::Value,
    outputs: &[v1::Product],
    index: &mut WorkflowOutputIndex,
) {
    match node {
        serde_json::Value::Object(map) => {
            if let (Some(asset_ref), Some(digest)) = (
                map.get("asset_ref").and_then(serde_json::Value::as_str),
                map.get("digest").and_then(serde_json::Value::as_str),
            ) {
                if asset_ref.starts_with("attempt:") && digest.starts_with("sha256:") {
                    if let Some(product) = outputs
                        .iter()
                        .find(|p| p.checkpoint.is_none() && p.digest == digest)
                    {
                        index.by_attempt_ref.insert(
                            asset_ref.to_owned(),
                            ChildOutputMeta {
                                child_id: child_id.to_owned(),
                                output: product.output.clone(),
                                index: (product.index > 0).then_some(product.index),
                                media_type: product.media_type.clone(),
                            },
                        );
                    }
                }
            }
            for child in map.values() {
                collect_attempt_bindings(child_id, child, outputs, index);
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                collect_attempt_bindings(child_id, item, outputs, index);
            }
        }
        _ => {}
    }
}

#[cfg_attr(not(feature = "wasm"), allow(dead_code))]
enum WorkflowRunError {
    Cancelled,
    TimedOut,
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
                "media_buffer_limit_exceeded: media buffer {bytes} bytes exceeds {MAX_MEDIA_BUFFER_BYTES} byte limit"
            ));
        }
        let next = self.total_bytes.saturating_add(bytes);
        if next > MAX_TOTAL_MEDIA_BYTES {
            return Err(format!(
                "media_memory_limit_exceeded: aggregate media buffers {next} bytes exceed {MAX_TOTAL_MEDIA_BYTES} byte limit"
            ));
        }
        self.total_bytes = next;
        Ok(())
    }

    fn check_image_budget(
        &self,
        width: u32,
        height: u32,
        decode_channels: usize,
    ) -> Result<(), String> {
        if width == 0 || height == 0 || width > MAX_MEDIA_DIMENSION || height > MAX_MEDIA_DIMENSION
        {
            return Err(format!(
                "decode_image: dimensions {width}x{height} out of 1..={MAX_MEDIA_DIMENSION} range"
            ));
        }
        let count = self.images.len().saturating_add(self.audios.len());
        if count >= MAX_MEDIA_HANDLES {
            return Err(format!(
                "media_handle_limit_exceeded: at most {MAX_MEDIA_HANDLES} live media handles permitted"
            ));
        }
        let decode_bytes = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(decode_channels))
            .ok_or_else(|| "decode_image: pixel buffer size overflow".to_owned())?;
        if decode_bytes > MAX_MEDIA_BUFFER_BYTES {
            return Err(format!(
                "media_buffer_limit_exceeded: decoded image {width}x{height} ({decode_bytes} bytes) exceeds {MAX_MEDIA_BUFFER_BYTES} byte limit"
            ));
        }
        let rgb_bytes = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(3))
            .ok_or_else(|| "decode_image: RGB buffer size overflow".to_owned())?;
        if self.total_bytes.saturating_add(rgb_bytes) > MAX_TOTAL_MEDIA_BYTES {
            return Err(format!(
                "media_memory_limit_exceeded: decoded image would exceed {MAX_TOTAL_MEDIA_BYTES} byte aggregate media limit"
            ));
        }
        Ok(())
    }

    fn decode_image(&mut self, bytes: &[u8]) -> Result<u32, String> {
        if bytes.is_empty() || bytes.len() > MAX_MEDIA_BUFFER_BYTES {
            return Err("invalid image payload size".into());
        }
        let (width, height, rgb) = if bytes.len() >= 8 && &bytes[..8] == b"\x89PNG\r\n\x1a\n" {
            let (w, h) = precheck_png_header(bytes)?;
            self.check_image_budget(w, h, 4)?;
            strassen_media::image::try_decode_png(bytes, false)
                .ok_or_else(|| "decode_image: unsupported or corrupt PNG payload".to_owned())?
        } else if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
            let header = decode_webp_lossless_header(bytes)
                .map_err(|e| format!("decode_image (webp header): {e}"))?;
            self.check_image_budget(header.width, header.height, 4)?;
            let (rgba, w, h) = decode_webp_lossless_rgba(bytes)
                .map_err(|e| format!("decode_image (webp): {e}"))?;
            let mut rgb = Vec::with_capacity((rgba.len() / 4) * 3);
            for px in rgba.chunks_exact(4) {
                rgb.extend_from_slice(&px[..3]);
            }
            (w, h, rgb)
        } else if bytes.starts_with(b"P6") {
            let (w, h) = precheck_ppm_header(bytes)?;
            self.check_image_budget(w, h, 3)?;
            try_decode_ppm_p6(bytes)
                .ok_or_else(|| "decode_image: corrupt PPM P6 payload".to_owned())?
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
        let count = self.images.len().saturating_add(self.audios.len());
        if count >= MAX_MEDIA_HANDLES {
            return Err(format!(
                "media_handle_limit_exceeded: at most {MAX_MEDIA_HANDLES} live media handles permitted"
            ));
        }
        let (sample_rate, estimated_bytes) = precheck_wav_header(bytes)?;
        if estimated_bytes > MAX_MEDIA_BUFFER_BYTES {
            return Err(format!(
                "media_buffer_limit_exceeded: decoded audio {estimated_bytes} bytes exceeds {MAX_MEDIA_BUFFER_BYTES} byte limit"
            ));
        }
        if self.total_bytes.saturating_add(estimated_bytes) > MAX_TOTAL_MEDIA_BYTES {
            return Err(format!(
                "media_memory_limit_exceeded: decoded audio would exceed {MAX_TOTAL_MEDIA_BYTES} byte aggregate media limit"
            ));
        }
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
fn precheck_png_header(bytes: &[u8]) -> Result<(u32, u32), String> {
    if bytes.len() < 24 || &bytes[12..16] != b"IHDR" {
        return Err("decode_image: malformed PNG IHDR header".into());
    }
    let width = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    let height = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
    Ok((width, height))
}

#[cfg_attr(not(feature = "wasm"), allow(dead_code))]
fn precheck_ppm_header(bytes: &[u8]) -> Result<(u32, u32), String> {
    if !bytes.starts_with(b"P6") {
        return Err("decode_image: expected PPM P6 header".into());
    }
    let mut pos = 2usize;
    let mut nums = [0u32; 3];
    for slot in &mut nums {
        while pos < bytes.len() {
            let b = bytes[pos];
            if b.is_ascii_whitespace() {
                pos += 1;
            } else if b == b'#' {
                while pos < bytes.len() && bytes[pos] != b'\n' {
                    pos += 1;
                }
            } else {
                break;
            }
        }
        let start = pos;
        while pos < bytes.len() && bytes[pos].is_ascii_digit() && pos - start < 16 {
            pos += 1;
        }
        if start == pos {
            return Err("decode_image: malformed PPM P6 dimensions".into());
        }
        let token = std::str::from_utf8(&bytes[start..pos])
            .map_err(|_| "decode_image: invalid PPM header UTF-8".to_owned())?;
        *slot = token
            .parse::<u32>()
            .map_err(|_| "decode_image: PPM dimension overflow".to_owned())?;
    }
    if nums[2] != 255 {
        return Err(format!(
            "decode_image: unsupported PPM maxval {} (expected 255)",
            nums[2]
        ));
    }
    Ok((nums[0], nums[1]))
}

#[cfg_attr(not(feature = "wasm"), allow(dead_code))]
fn precheck_wav_header(bytes: &[u8]) -> Result<(u32, usize), String> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("decode_audio: expected RIFF/WAVE header".into());
    }
    let mut pos = 12usize;
    let mut audio_fmt = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut data_size: Option<usize> = None;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        let body_start = pos + 8;
        let body_end = body_start
            .checked_add(size)
            .ok_or_else(|| "decode_audio: WAV chunk size overflow".to_owned())?;
        if id == b"fmt " && size >= 16 && body_end <= bytes.len() {
            audio_fmt = u16::from_le_bytes([bytes[body_start], bytes[body_start + 1]]);
            channels = u16::from_le_bytes([bytes[body_start + 2], bytes[body_start + 3]]);
            sample_rate = u32::from_le_bytes([
                bytes[body_start + 4],
                bytes[body_start + 5],
                bytes[body_start + 6],
                bytes[body_start + 7],
            ]);
            bits_per_sample = u16::from_le_bytes([bytes[body_start + 14], bytes[body_start + 15]]);
        } else if id == b"data" {
            data_size = Some(size);
        }
        if body_end > bytes.len() {
            if data_size.is_some() {
                break;
            }
            return Err("decode_audio: truncated WAV chunk".into());
        }
        pos = body_end
            .checked_add(size & 1)
            .ok_or_else(|| "decode_audio: WAV offset overflow".to_owned())?;
    }
    let data_bytes = data_size.ok_or_else(|| "decode_audio: missing WAV data chunk".to_owned())?;
    if !matches!(channels, 1 | 2) || !matches!((audio_fmt, bits_per_sample), (1, 16) | (3, 32)) {
        return Err(
            "decode_audio: unsupported WAV format (expected mono/stereo PCM16 or float32)".into(),
        );
    }
    let bytes_per_frame = usize::from(channels) * usize::from(bits_per_sample / 8);
    let frames = data_bytes / bytes_per_frame.max(1);
    let decoded_bytes = frames
        .checked_mul(8)
        .ok_or_else(|| "decode_audio: decoded audio buffer overflow".to_owned())?;
    Ok((
        if sample_rate > 0 { sample_rate } else { 44_100 },
        decoded_bytes,
    ))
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
        UpdateDeadline,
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
        timed_out: Arc<AtomicBool>,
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
            if self.timed_out.load(Ordering::Acquire) {
                return Err("workflow_timeout: workflow deadline exceeded".into());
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

            let prior_child_runs = {
                let guard = self.record.lock().unwrap_or_else(|e| e.into_inner());
                guard.state.child_runs.clone()
            };

            let res = self.dispatcher.call_tool(
                &self.workflow_id,
                step_index,
                &target_trimmed,
                &json_input,
                stays,
                &prior_child_runs,
                &self.cancel_flag,
                &self.timed_out,
                &move |run_id: &str| {
                    let mut guard = rec_for_start.lock().unwrap_or_else(|e| e.into_inner());
                    if guard.cancel_flag.load(Ordering::Acquire) {
                        return Err("cancelled: workflow cancellation requested".into());
                    }
                    if guard.timed_out.load(Ordering::Acquire) {
                        return Err("workflow_timeout: workflow deadline exceeded".into());
                    }
                    *started_id_cb.lock().unwrap_or_else(|e| e.into_inner()) =
                        Some(run_id.to_owned());
                    guard.active_child_runs.push(run_id.to_owned());
                    guard.state.child_runs.push(run_id.to_owned());
                    guard.push_event(WorkflowEventKind::Step {
                        target: target_for_start.clone(),
                        run_id: run_id.to_owned(),
                        status: "running".into(),
                    });
                    Ok(())
                },
            );

            let run_id_opt = started_id.lock().unwrap_or_else(|e| e.into_inner()).clone();
            let final_status = match &res {
                Ok(_) => "succeeded",
                Err(_) if self.cancel_flag.load(Ordering::Acquire) => "canceled",
                Err(_) if self.timed_out.load(Ordering::Acquire) => "timed_out",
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
            if self.timed_out.load(Ordering::Acquire) {
                return Err("workflow_timeout: workflow deadline exceeded".into());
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
            let raw_ref = artifact_ref.trim().to_owned();
            if raw_ref.is_empty() || raw_ref.len() > 1024 {
                return Err("artifact-ref must be 1..=1024 bytes".into());
            }
            if self.emitted_outputs >= self.max_outputs {
                return Err(format!(
                    "output_count_limit_exceeded: workflow exceeded max {} emitted outputs",
                    self.max_outputs
                ));
            }
            let child_runs = {
                let guard = self.record.lock().unwrap_or_else(|e| e.into_inner());
                guard.state.child_runs.clone()
            };
            let normalized_ref = self
                .dispatcher
                .normalize_emitted_ref(&child_runs, &raw_ref)?;
            self.emitted_outputs += 1;
            let mut guard = self.record.lock().unwrap_or_else(|e| e.into_inner());
            record_emitted_output(&mut guard, name, normalized_ref);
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
        wake: WatchdogWake,
        handle: Option<std::thread::JoinHandle<()>>,
    }

    impl WatchdogGuard {
        fn spawn(
            engine: Engine,
            cancel_flag: Arc<AtomicBool>,
            wake: WatchdogWake,
            timed_out: Arc<AtomicBool>,
            deadline: Option<Instant>,
            record: Arc<Mutex<WorkflowRecord>>,
            dispatcher: Arc<dyn WorkflowDispatcher>,
        ) -> Result<Self, WorkflowRunError> {
            let wake_bg = Arc::clone(&wake);
            let vault_scope = crate::sealed_vault::current_scope();
            let handle = std::thread::Builder::new()
                .name("cozy-wf-epoch".into())
                .spawn(move || {
                    crate::sealed_vault::within_optional_scope(vault_scope, || {
                        let mut sig = wake_bg.0.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if sig.done {
                                break;
                            }
                            if sig.canceled || cancel_flag.load(Ordering::Acquire) {
                                drop(sig);
                                engine.increment_epoch();
                                break;
                            }
                            match deadline {
                                Some(dl) => {
                                    let now = Instant::now();
                                    if now >= dl {
                                        drop(sig);
                                        timed_out.store(true, Ordering::Release);
                                        let active = {
                                            let guard =
                                                record.lock().unwrap_or_else(|e| e.into_inner());
                                            guard.active_child_runs.clone()
                                        };
                                        for child_id in active {
                                            dispatcher.cancel_child_run(&child_id);
                                        }
                                        engine.increment_epoch();
                                        break;
                                    }
                                    let (next, _) = wake_bg
                                        .1
                                        .wait_timeout(sig, dl.saturating_duration_since(now))
                                        .unwrap_or_else(|e| e.into_inner());
                                    sig = next;
                                }
                                None => {
                                    sig = wake_bg
                                        .1
                                        .wait(sig)
                                        .unwrap_or_else(|e| e.into_inner());
                                }
                            }
                        }
                    })
                })
                .map_err(|e| WorkflowRunError::Failed {
                    code: "wasm_io_error",
                    message: format!("failed to spawn epoch watchdog: {e}"),
                })?;
            Ok(Self {
                wake,
                handle: Some(handle),
            })
        }
    }

    impl Drop for WatchdogGuard {
        fn drop(&mut self) {
            {
                let mut sig = self.wake.0.lock().unwrap_or_else(|e| e.into_inner());
                sig.done = true;
                self.wake.1.notify_all();
            }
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
            cancel_wake: WatchdogWake,
            timed_out: Arc<AtomicBool>,
            deadline: Option<Instant>,
            record: Arc<Mutex<WorkflowRecord>>,
            dispatcher: Arc<dyn WorkflowDispatcher>,
        ) -> Result<(String, u64), WorkflowRunError> {
            if cancel_flag.load(Ordering::Acquire) {
                return Err(WorkflowRunError::Cancelled);
            }
            if deadline.is_some_and(|dl| Instant::now() >= dl) {
                timed_out.store(true, Ordering::Release);
                return Err(WorkflowRunError::TimedOut);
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
                timed_out: Arc::clone(&timed_out),
                record: Arc::clone(&record),
                dispatcher: Arc::clone(&dispatcher),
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
            let cb_cancel = Arc::clone(&cancel_flag);
            let cb_timed_out = Arc::clone(&timed_out);
            store.epoch_deadline_callback(move |_| {
                if cb_cancel.load(Ordering::Acquire) {
                    return Ok(UpdateDeadline::Interrupt);
                }
                if cb_timed_out.load(Ordering::Acquire)
                    || deadline.is_some_and(|dl| Instant::now() >= dl)
                {
                    cb_timed_out.store(true, Ordering::Release);
                    return Ok(UpdateDeadline::Interrupt);
                }
                Ok(UpdateDeadline::Continue(1))
            });

            let _watchdog = WatchdogGuard::spawn(
                self.engine.clone(),
                Arc::clone(&cancel_flag),
                cancel_wake,
                Arc::clone(&timed_out),
                deadline,
                record,
                dispatcher,
            )?;

            let instance = self.instance_pre.instantiate(&mut store).map_err(|e| {
                classify_error(
                    &store.data().limits,
                    e,
                    cancel_flag.load(Ordering::Acquire),
                    timed_out.load(Ordering::Acquire),
                )
            })?;
            let rt = workflow_bindings::Runtime::new(&mut store, &instance).map_err(|e| {
                WorkflowRunError::Failed {
                    code: "wasm_instantiate_failed",
                    message: format!("{e}"),
                }
            })?;

            let call_res = rt.call_run(&mut store);
            let cancelled = cancel_flag.load(Ordering::Acquire);
            let expired = timed_out.load(Ordering::Acquire)
                || deadline.is_some_and(|dl| Instant::now() >= dl);
            drop(_watchdog);

            if cancelled {
                return Err(WorkflowRunError::Cancelled);
            }
            if expired {
                return Err(WorkflowRunError::TimedOut);
            }
            let guest_res = call_res
                .map_err(|e| classify_error(&store.data().limits, e, cancelled, expired))?;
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
        timed_out: bool,
    ) -> WorkflowRunError {
        if cancelled {
            return WorkflowRunError::Cancelled;
        }
        if timed_out {
            return WorkflowRunError::TimedOut;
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
                Kind::Unavailable,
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
            _cancel_wake: WatchdogWake,
            _timed_out: Arc<AtomicBool>,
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
        block_until_stop: AtomicBool,
    }

    impl WorkflowDispatcher for MockDispatcher {
        fn call_tool(
            &self,
            workflow_id: &str,
            step_index: u32,
            target: &str,
            json_input: &str,
            stays: bool,
            _prior_child_runs: &[String],
            cancel_flag: &AtomicBool,
            timed_out: &AtomicBool,
            on_starting: &dyn Fn(&str) -> Result<(), String>,
        ) -> Result<(String, String), String> {
            let run_id = format!("{workflow_id}-mock-{step_index}");
            on_starting(&run_id)?;
            self.calls
                .lock()
                .unwrap()
                .push((target.to_owned(), json_input.to_owned(), stays));
            if self.block_until_stop.load(Ordering::Acquire) {
                while !cancel_flag.load(Ordering::Acquire) && !timed_out.load(Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(10));
                }
                return Err("stopped".into());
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
    fn preserve_child_run_matches_exact_output_ref_prefix() {
        let emitted = vec!["run:wf-1-mock-10/outputs/image".to_owned()];
        assert!(should_preserve_child_run("wf-1-mock-10", &emitted));
        // Must NOT match substring prefix collision `wf-1-mock-1` against `wf-1-mock-10`.
        assert!(!should_preserve_child_run("wf-1-mock-1", &emitted));
    }

    #[test]
    fn media_prechecks_reject_oom_bombs_before_decoding() {
        let mut table = MediaHandleTable::new();
        let mut png_bomb = Vec::new();
        png_bomb.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        png_bomb.extend_from_slice(&13u32.to_be_bytes());
        png_bomb.extend_from_slice(b"IHDR");
        png_bomb.extend_from_slice(&4096u32.to_be_bytes());
        png_bomb.extend_from_slice(&4096u32.to_be_bytes());
        png_bomb.extend_from_slice(&[8, 2, 0, 0, 0, 0, 0, 0, 0]);
        assert!(table
            .decode_image(&png_bomb)
            .unwrap_err()
            .contains("media_buffer_limit_exceeded"));

        let ppm_bomb = b"P6\n5000 5000\n255\n\x00\x00\x00";
        assert!(table
            .decode_image(ppm_bomb)
            .unwrap_err()
            .contains("media_buffer_limit_exceeded"));

        let mut wav_bomb = Vec::new();
        wav_bomb.extend_from_slice(b"RIFF");
        wav_bomb.extend_from_slice(&(36u32 + 32 * 1024 * 1024).to_le_bytes());
        wav_bomb.extend_from_slice(b"WAVEfmt ");
        wav_bomb.extend_from_slice(&16u32.to_le_bytes());
        wav_bomb.extend_from_slice(&1u16.to_le_bytes());
        wav_bomb.extend_from_slice(&1u16.to_le_bytes());
        wav_bomb.extend_from_slice(&48_000u32.to_le_bytes());
        wav_bomb.extend_from_slice(&(48_000u32 * 2).to_le_bytes());
        wav_bomb.extend_from_slice(&2u16.to_le_bytes());
        wav_bomb.extend_from_slice(&16u16.to_le_bytes());
        wav_bomb.extend_from_slice(b"data");
        wav_bomb.extend_from_slice(&(32u32 * 1024 * 1024).to_le_bytes());
        assert!(table
            .decode_audio(&wav_bomb)
            .unwrap_err()
            .contains("media_buffer_limit_exceeded"));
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
                .launch_with_dispatcher("actor-1".into(), Arc::clone(&dispatcher), req, None)
                .unwrap_err();
            assert_eq!(err.kind, Kind::Validation);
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
        for _ in 0..300 {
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
            .launch_with_dispatcher(actor_id(owner_actor()), dispatcher, req, None)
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
                None,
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
                None,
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
                None,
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
    fn wasm_workflow_cancellation_and_timeout_propagate_to_active_child_run_and_purge_all() {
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
        // 1. Explicit cancellation
        let mgr = Arc::new(WorkflowManager::new());
        let mock = Arc::new(MockDispatcher::default());
        mock.block_until_stop.store(true, Ordering::Release);
        let dispatcher: Arc<dyn WorkflowDispatcher> = mock.clone();

        mgr.launch_with_dispatcher(
            actor_id(owner_actor()),
            dispatcher,
            WorkflowRequest {
                id: "wf-cancel".into(),
                wasm_base64: base64::engine::general_purpose::STANDARD.encode(&wasm),
                ..Default::default()
            },
            None,
        )
        .unwrap();

        for _ in 0..100 {
            if !mock.calls.lock().unwrap().is_empty() {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(!mock.calls.lock().unwrap().is_empty());

        let canceled = mgr.cancel(owner_actor(), "wf-cancel").unwrap();
        assert_eq!(canceled.status, WorkflowStatus::Canceled);
        assert_eq!(
            *mock.canceled.lock().unwrap(),
            vec!["wf-cancel-mock-1".to_owned()]
        );

        // Wait for background thread to run zero-trace purge on canceled workflow.
        for _ in 0..100 {
            if !mock.purged.lock().unwrap().is_empty() {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            *mock.purged.lock().unwrap(),
            vec!["wf-cancel-mock-1".to_owned()]
        );

        // 2. Timeout expires blocked call_tool -> Failed with `workflow_timeout`, cancels + purges child.
        let mock_to = Arc::new(MockDispatcher::default());
        mock_to.block_until_stop.store(true, Ordering::Release);
        mgr.launch_with_dispatcher(
            actor_id(owner_actor()),
            mock_to.clone(),
            WorkflowRequest {
                id: "wf-timeout".into(),
                wasm_base64: base64::engine::general_purpose::STANDARD.encode(&wasm),
                timeout_s: Some(1),
                ..Default::default()
            },
            None,
        )
        .unwrap();
        let done_to = wait_terminal(&mgr, "wf-timeout");
        assert_eq!(done_to.status, WorkflowStatus::Failed);
        assert_eq!(done_to.error_code.as_deref(), Some("workflow_timeout"));
        assert_eq!(
            *mock_to.canceled.lock().unwrap(),
            vec!["wf-timeout-mock-1".to_owned()]
        );
        for _ in 0..100 {
            if !mock_to.purged.lock().unwrap().is_empty() {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            *mock_to.purged.lock().unwrap(),
            vec!["wf-timeout-mock-1".to_owned()]
        );
    }

    #[cfg(feature = "wasm")]
    #[test]
    fn retention_eviction_skips_running_and_evicts_oldest_terminal_workflow() {
        let fast_wasm = wat_bytes(
            r#"
(component
  (core module $m
    (memory (export "memory") 1)
    (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32) (i32.const 1024))
    (data (i32.const 100) "{}")
    (func (export "run") (result i32)
      (i32.store8 (i32.const 200) (i32.const 0))
      (i32.store (i32.const 204) (i32.const 100))
      (i32.store (i32.const 208) (i32.const 2))
      (i32.const 200)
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
        let spin_wasm = wat_bytes(
            r#"
(component
  (core module $m
    (memory (export "memory") 1)
    (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32) (i32.const 1024))
    (func (export "run") (result i32) (loop $s (br $s)) (i32.const 0))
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
            max_retained_workflows: 2,
            ..WorkflowLimits::default()
        }));
        let dispatcher: Arc<dyn WorkflowDispatcher> = Arc::new(MockDispatcher::default());

        // Slot 1: long-running workflow at head of order queue.
        mgr.launch_with_dispatcher(
            actor_id(owner_actor()),
            Arc::clone(&dispatcher),
            WorkflowRequest {
                id: "wf-running-1".into(),
                wasm_base64: base64::engine::general_purpose::STANDARD.encode(&spin_wasm),
                ..Default::default()
            },
            None,
        )
        .unwrap();
        // Slot 2: fast workflow that becomes terminal behind `wf-running-1`.
        mgr.launch_with_dispatcher(
            actor_id(owner_actor()),
            Arc::clone(&dispatcher),
            WorkflowRequest {
                id: "wf-done-2".into(),
                wasm_base64: base64::engine::general_purpose::STANDARD.encode(&fast_wasm),
                ..Default::default()
            },
            None,
        )
        .unwrap();
        wait_terminal(&mgr, "wf-done-2");

        // Slot 3: must skip `wf-running-1` and evict `wf-done-2`!
        mgr.launch_with_dispatcher(
            actor_id(owner_actor()),
            Arc::clone(&dispatcher),
            WorkflowRequest {
                id: "wf-done-3".into(),
                wasm_base64: base64::engine::general_purpose::STANDARD.encode(&fast_wasm),
                ..Default::default()
            },
            None,
        )
        .unwrap();
        wait_terminal(&mgr, "wf-done-3");
        assert!(mgr.get(owner_actor(), "wf-running-1").is_ok());
        assert!(mgr.get(owner_actor(), "wf-done-2").is_err());
        assert!(mgr.get(owner_actor(), "wf-done-3").is_ok());

        // Cleanup the spinning workflow.
        let _ = mgr.cancel(owner_actor(), "wf-running-1");
    }

    fn test_runs_and_identity(
        dir: &std::path::Path,
        worker_id: &str,
        keys: crate::api::auth::Keys,
    ) -> (Arc<crate::api::MachineIdentity>, Arc<Runs>) {
        test_runs_and_identity_mode(dir, worker_id, keys, false)
    }

    fn test_runs_and_identity_mode(
        dir: &std::path::Path,
        worker_id: &str,
        keys: crate::api::auth::Keys,
        zero_trace: bool,
    ) -> (Arc<crate::api::MachineIdentity>, Arc<Runs>) {
        let root = dir.join("root");
        let engine = root.join("var/lib/cozy/engine");
        let generations = engine.join("generations");
        let store_dir = dir.join("store");
        let logs = dir.join("logs");
        let store_logs = store_dir.join("logs");
        std::fs::create_dir_all(&engine).unwrap();
        std::fs::create_dir_all(&generations).unwrap();
        std::fs::create_dir_all(&logs).unwrap();
        std::fs::create_dir_all(&store_logs).unwrap();

        let store = crate::storage::open(&store_dir).unwrap();
        let origin = crate::origin::Machine::new(store.clone(), None).unwrap();
        let service = crate::service::Service::open_with_zero_trace(
            &engine,
            &generations,
            1,
            store,
            zero_trace,
            false,
        )
        .unwrap();
        let objects = Arc::new(crate::objects::Objects::new(service.engine.clone()));
        let paths = crate::machine::update::Paths::new(&engine, &root);
        let publisher = crate::published::Publisher::new(origin.clone());
        let lifecycle =
            crate::machine::lifecycle::Lifecycle::open(dir.join("idle.json"), false, true, 900_000)
                .unwrap();
        let updates = crate::machine::update::Updates::open(
            paths.clone(),
            service.engine.clone(),
            Some(lifecycle.clone()),
            Some(origin),
        )
        .unwrap();

        let authority = crate::api::auth::Authority {
            worker_id: worker_id.to_owned(),
            fingerprint: worker_id.to_owned(),
            rental: false,
            boot_id: "boot-wf-test-1".into(),
            keys,
        };
        let identity = Arc::new(crate::api::MachineIdentity {
            authority,
            cert_pem: String::new(),
            key_pem: String::new(),
            cert_der: Vec::new(),
            readiness: crate::machine::receipt::Readiness::open(None, false).unwrap(),
            started_at_ms: 1,
            lifecycle,
            hubs: Vec::new(),
            updates,
            webrtc: None,
            player: crate::machine::player::Reach::default(),
            webrtc_bound: None,
            webrtc_cert: std::sync::OnceLock::new(),
            store: store_dir,
            store_logs,
            logs,
            gpus: Vec::new(),
            gpu_problems: Vec::new(),
            gpu_memory_limit: None,
            gpu_samples: None,
            mode: "shared",
            stuck: crate::machine::stuck::Before::watch(Vec::new(), paths, false),
            broken: None,
            reach_addresses: Arc::default(),
            home: platform::paths::Home::under(dir),
            pairing: Arc::new(crate::machine::pair::PairingStore::new()),
            vault_store: None,
            remote_pair_listener: None,
        });
        let runs = Arc::new(Runs {
            service,
            objects,
            publisher,
            own_hub: None,
            contexts: Default::default(),
            projection: Default::default(),
            workflows: Arc::new(WorkflowManager::new()),
            need_fetches: Default::default(),
        });
        (identity, runs)
    }

    fn seed_completed_run_output(
        runs: &Runs,
        actor: VerifiedActor,
        req_id: &str,
        output_name: &str,
        index: u32,
        media_type: &str,
        bytes: &[u8],
    ) -> String {
        seed_completed_run_output_with_inputs(
            runs,
            actor,
            req_id,
            output_name,
            index,
            media_type,
            bytes,
            &[],
            Vec::new(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn seed_completed_run_output_with_inputs(
        runs: &Runs,
        actor: VerifiedActor,
        req_id: &str,
        output_name: &str,
        index: u32,
        media_type: &str,
        bytes: &[u8],
        input_objects: &[tensorfs::format::ObjectRef],
        inputs: Vec<crate::journal::InputFile>,
    ) -> String {
        let actor_str = actor_id(actor);
        let digest_raw = tensorfs::sha256::digest(bytes);
        let hex = tensorfs::sha256::hex(&digest_raw);
        let object = tensorfs::format::ObjectRef {
            sha256: hex.clone(),
            length: bytes.len() as u64,
        };
        let req_digest = format!(
            "sha256:{}",
            tensorfs::sha256::hex(&tensorfs::sha256::digest(req_id.as_bytes()))
        );
        let accepting = crate::journal::Accepting {
            id: req_id,
            digest: &req_digest,
            invocation: crate::journal::Invocation {
                package: "test/pkg".into(),
                entrypoint: "generate".into(),
                inputs,
                ..Default::default()
            },
            objects: input_objects,
            spec: b"{}",
        };
        let (record, created) = runs
            .service
            .engine
            .accept_runs(&actor_str, vec![accepting], false)
            .unwrap()
            .into_iter()
            .next()
            .unwrap()
            .unwrap();
        assert!(created);
        let exec_id = record.id;
        let mut cursor = std::io::Cursor::new(bytes);
        let native = crate::products::retain(
            &runs.service.engine,
            &actor_str,
            &exec_id,
            &format!("owner:{req_id}:{output_name}:{index}"),
            &mut cursor,
            &object,
        )
        .unwrap();
        let (op, pos) = if index > 0 {
            (crate::stored::RunProductOp::Append, index - 1)
        } else {
            (crate::stored::RunProductOp::Set, 0)
        };
        let product = crate::stored::RunProduct {
            output: output_name.to_owned(),
            checkpoint: None,
            op: op as i32,
            index: pos,
            content: Some(crate::stored::Ref {
                digest: digest_raw.to_vec(),
                length: bytes.len() as u64,
            }),
            media_type: media_type.to_owned(),
            label: String::new(),
            source: Some(native),
            parts: Vec::new(),
        };
        assert!(runs
            .service
            .engine
            .with_journal(|j| j.claim(&exec_id, 0))
            .unwrap());
        runs.service
            .engine
            .append_product(&exec_id, |_| Ok(Some(crate::products::encode(&product))))
            .unwrap();
        runs.service
            .engine
            .finish(
                &exec_id,
                crate::journal::Outcome::Completed(crate::journal::ResultRecord {
                    value: serde_json::json!({}),
                    artifacts: Vec::new(),
                    asset_bindings: Vec::new(),
                    adjustments: Vec::new(),
                }),
            )
            .unwrap();
        format!("sha256:{hex}")
    }

    #[test]
    fn call_tool_chaining_resolves_run_outputs_and_artifacts_and_rejects_cross_workflow() {
        let dir = tempfile::tempdir().unwrap();
        let key_a = api::machine::capability::MlDsa65Keypair::from_seed(&[11u8; 32]).unwrap();
        let key_b = api::machine::capability::MlDsa65Keypair::from_seed(&[22u8; 32]).unwrap();
        let keys =
            crate::api::auth::Keys::fixed(vec![key_a.verifying_key(), key_b.verifying_key()]);
        let (_identity, runs) = test_runs_and_identity(dir.path(), "wf-worker-1", keys);

        let actor_a = VerifiedActor {
            public_key: key_a.verifying_key().actor_bytes(),
            owner: false,
        };
        let actor_b = VerifiedActor {
            public_key: key_b.verifying_key().actor_bytes(),
            owner: false,
        };

        let img1 = b"\x89PNG\r\n\x1a\nstep1-png-bytes";
        let digest1 = seed_completed_run_output(
            &runs,
            actor_a,
            "wf-a-step-1-aaaa1111",
            "image",
            0,
            "image/png",
            img1,
        );
        let frame1 = b"RIFF1234WEBPframe1";
        let frame_digest = seed_completed_run_output(
            &runs,
            actor_a,
            "wf-a-step-2-bbbb2222",
            "frames",
            1,
            "image/webp",
            frame1,
        );
        // Same-actor run belonging to a DIFFERENT workflow, and a run belonging to another actor.
        let other_wf_digest = seed_completed_run_output(
            &runs,
            actor_a,
            "wf-other-step-1-cccc3333",
            "image",
            0,
            "image/png",
            b"\x89PNG\r\n\x1a\nother-wf",
        );
        let _ = other_wf_digest;
        seed_completed_run_output(
            &runs,
            actor_b,
            "wf-b-step-1-dddd4444",
            "image",
            0,
            "image/png",
            b"\x89PNG\r\n\x1a\nactor-b",
        );

        let own_art_bytes = b"\x89PNG\r\n\x1a\nown-uploaded-artifact";
        let own_art_hex = tensorfs::sha256::hex(&tensorfs::sha256::digest(own_art_bytes));
        let own_art_digest = format!("sha256:{own_art_hex}");
        runs.objects
            .carried(&actor_id(actor_a), &own_art_digest, own_art_bytes)
            .unwrap();

        let other_art_bytes = b"\x89PNG\r\n\x1a\nactor-b-private-artifact";
        let other_art_hex = tensorfs::sha256::hex(&tensorfs::sha256::digest(other_art_bytes));
        let other_art_digest = format!("sha256:{other_art_hex}");
        runs.objects
            .carried(&actor_id(actor_b), &other_art_digest, other_art_bytes)
            .unwrap();

        let dispatcher =
            EngineRunsDispatcher::new(Arc::clone(&runs), actor_a, "wf-a".into());
        let child_runs = vec![
            "wf-a-step-1-aaaa1111".to_owned(),
            "wf-a-step-2-bbbb2222".to_owned(),
        ];

        // 1. Top-level string, array elements, and deeply nested prompt images all resolve into `v1::InputFile`.
        let mut payload = serde_json::json!({
            "image": "run:wf-a-step-1-aaaa1111/outputs/image",
            "images": [
                "run:wf-a-step-1-aaaa1111/outputs/image",
                format!("artifact:{own_art_digest}")
            ],
            "prompts": [
                {
                    "text": "run: describe the artifact: inside prose safely",
                    "images": ["run:wf-a-step-2-bbbb2222/outputs/frames/1"]
                }
            ]
        });
        let inputs = resolve_json_inputs(&mut payload, &|parsed| {
            dispatcher.resolve_tool_input(&child_runs, parsed)
        })
        .unwrap();
        assert_eq!(payload["image"], digest1);
        assert_eq!(payload["images"][0], digest1);
        assert_eq!(payload["images"][1], own_art_digest);
        assert_eq!(
            payload["prompts"][0]["text"],
            "run: describe the artifact: inside prose safely"
        );
        assert_eq!(payload["prompts"][0]["images"][0], frame_digest);
        assert_eq!(inputs.len(), 4);
        assert_eq!(
            inputs[0],
            v1::InputFile {
                field: "image".into(),
                digest: digest1.clone(),
                length: img1.len() as u64,
                media_type: "image/png".into(),
                order: 0,
            }
        );
        assert_eq!(inputs[1].field, "images.0");
        assert_eq!(inputs[1].order, 0);
        assert_eq!(inputs[2].field, "images.1");
        assert_eq!(inputs[2].digest, own_art_digest);
        assert_eq!(inputs[2].order, 1);
        assert_eq!(inputs[3].field, "prompts.0.images.0");
        assert_eq!(inputs[3].digest, frame_digest);
        assert_eq!(inputs[3].order, 0);

        // 2. Fail closed on cross-workflow `run:...` (even owned by same actor or even by owner!).
        let owner_dispatcher =
            EngineRunsDispatcher::new(Arc::clone(&runs), owner_actor(), "wf-a".into());
        let mut cross_wf = serde_json::json!({
            "image": "run:wf-other-step-1-cccc3333/outputs/image"
        });
        let err = resolve_json_inputs(&mut cross_wf, &|parsed| {
            dispatcher.resolve_tool_input(&child_runs, parsed)
        })
        .unwrap_err();
        assert!(err.contains("does not belong to this workflow"), "{err}");

        let err_owner = resolve_json_inputs(
            &mut serde_json::json!({ "image": "run:wf-other-step-1-cccc3333/outputs/image" }),
            &|parsed| owner_dispatcher.resolve_tool_input(&child_runs, parsed),
        )
        .unwrap_err();
        assert!(
            err_owner.contains("does not belong to this workflow"),
            "{err_owner}"
        );

        // 3. Fail closed on unauthorized actor `artifact:sha256:...` and `run:<other_actor>/...`.
        let mut cross_actor_run = serde_json::json!({
            "image": "run:wf-b-step-1-dddd4444/outputs/image"
        });
        assert!(resolve_json_inputs(&mut cross_actor_run, &|parsed| {
            dispatcher.resolve_tool_input(&child_runs, parsed)
        })
        .is_err());

        let mut unauth_art = serde_json::json!({
            "images": [format!("artifact:{other_art_digest}")]
        });
        let err_art = resolve_json_inputs(&mut unauth_art, &|parsed| {
            dispatcher.resolve_tool_input(&child_runs, parsed)
        })
        .unwrap_err();
        assert!(err_art.contains("not accessible"), "{err_art}");

        let mut invalid_attempt = serde_json::json!({
            "image": "attempt:forged/image/0"
        });
        let err_att = resolve_json_inputs(&mut invalid_attempt, &|parsed| {
            dispatcher.resolve_tool_input(&child_runs, parsed)
        })
        .unwrap_err();
        assert!(err_att.contains("unknown spool ref"), "{err_att}");
    }

    #[test]
    fn emit_output_normalizes_refs_and_preserves_artifact_child_runs() {
        let dir = tempfile::tempdir().unwrap();
        let key_a = api::machine::capability::MlDsa65Keypair::from_seed(&[31u8; 32]).unwrap();
        let key_b = api::machine::capability::MlDsa65Keypair::from_seed(&[32u8; 32]).unwrap();
        let keys =
            crate::api::auth::Keys::fixed(vec![key_a.verifying_key(), key_b.verifying_key()]);
        let (_identity, runs) = test_runs_and_identity(dir.path(), "wf-worker-2", keys);

        let actor_a = VerifiedActor {
            public_key: key_a.verifying_key().actor_bytes(),
            owner: false,
        };
        let actor_b = VerifiedActor {
            public_key: key_b.verifying_key().actor_bytes(),
            owner: false,
        };

        let bytes = b"\x89PNG\r\n\x1a\nemit-norm";
        let digest = seed_completed_run_output(
            &runs,
            actor_a,
            "wf-norm-step-1-12345678",
            "image",
            0,
            "image/png",
            bytes,
        );
        let unauth_bytes = b"\x89PNG\r\n\x1a\nunauth";
        let unauth_digest = format!(
            "sha256:{}",
            tensorfs::sha256::hex(&tensorfs::sha256::digest(unauth_bytes))
        );
        runs.objects
            .carried(&actor_id(actor_b), &unauth_digest, unauth_bytes)
            .unwrap();

        let dispatcher =
            EngineRunsDispatcher::new(Arc::clone(&runs), actor_a, "wf-norm".into());
        dispatcher.record_child_outputs(
            "wf-norm-step-1-12345678",
            &serde_json::json!({
                "image": { "asset_ref": "attempt:42/image/0", "digest": digest }
            }),
            &[v1::Product {
                output: "image".into(),
                index: 0,
                digest: digest.clone(),
                media_type: "image/png".into(),
                length: bytes.len() as u64,
                ..Default::default()
            }],
        );
        let child_runs = vec!["wf-norm-step-1-12345678".to_owned()];

        assert_eq!(
            dispatcher
                .normalize_emitted_ref(&child_runs, "run:wf-norm-step-1-12345678/image")
                .unwrap(),
            "run:wf-norm-step-1-12345678/outputs/image"
        );
        assert_eq!(
            dispatcher
                .normalize_emitted_ref(&child_runs, "attempt:42/image/0")
                .unwrap(),
            "run:wf-norm-step-1-12345678/outputs/image"
        );
        let art_ref = dispatcher
            .normalize_emitted_ref(&child_runs, &format!("artifact:{digest}"))
            .unwrap();
        assert_eq!(art_ref, format!("artifact:{digest}"));
        assert!(dispatcher.child_digest_emitted("wf-norm-step-1-12345678", &[art_ref]));

        assert!(dispatcher
            .normalize_emitted_ref(&child_runs, "attempt:999/image/0")
            .unwrap_err()
            .contains("unknown or unauthorized spool ref"));
        assert!(dispatcher
            .normalize_emitted_ref(&child_runs, &format!("artifact:{unauth_digest}"))
            .is_err());
        assert!(dispatcher
            .normalize_emitted_ref(&child_runs, "run:other-child/outputs/image")
            .is_err());
    }

    #[tokio::test]
    async fn workflow_output_lookup_and_http_route_enforces_scope_and_streams_bytes() {
        use axum::{
            body::Body,
            http::{header, Method, Request, StatusCode},
            Router,
        };
        use http_body_util::BodyExt as _;
        use tower_service::Service;

        let dir = tempfile::tempdir().unwrap();
        let key_a = api::machine::capability::MlDsa65Keypair::from_seed(&[41u8; 32]).unwrap();
        let key_b = api::machine::capability::MlDsa65Keypair::from_seed(&[42u8; 32]).unwrap();
        let vk_a = key_a.verifying_key();
        let vk_b = key_b.verifying_key();
        let keys = crate::api::auth::Keys::read(
            vec![],
            move || {
                Ok(crate::api::auth::HomeKeys {
                    keys: vec![vk_a.clone(), vk_b.clone()],
                    tiers: HashMap::new(),
                })
            },
            || [(0, None); 2],
        )
        .unwrap();

        let worker_id = "wf-http-worker";
        let (identity, runs) = test_runs_and_identity(dir.path(), worker_id, keys);
        let actor_a = VerifiedActor {
            public_key: key_a.verifying_key().actor_bytes(),
            owner: false,
        };

        let final_png = b"\x89PNG\r\n\x1a\nworkflow-final-output-bytes";
        seed_completed_run_output(
            &runs,
            actor_a,
            "wf-dl-step-1-deadbeef",
            "image",
            0,
            "image/png",
            final_png,
        );

        let blob_png = b"\x89PNG\r\n\x1a\nworkflow-artifact-output-bytes";
        let blob_digest = format!(
            "sha256:{}",
            tensorfs::sha256::hex(&tensorfs::sha256::digest(blob_png))
        );
        runs.objects
            .carried(&actor_id(actor_a), &blob_digest, blob_png)
            .unwrap();

        let dispatcher: Arc<dyn WorkflowDispatcher> = Arc::new(EngineRunsDispatcher::new(
            Arc::clone(&runs),
            actor_a,
            "wf-download-test".into(),
        ));
        let wf_id = "wf-download-test";
        let state = WorkflowState {
            id: wf_id.into(),
            name: "flow.wasm".into(),
            status: WorkflowStatus::Succeeded,
            wasm_sha256: "00".repeat(32),
            started_at_ms: now_ms(),
            finished_at_ms: Some(now_ms()),
            outputs: vec![
                WorkflowOutput {
                    name: "final".into(),
                    artifact_ref: "run:wf-dl-step-1-deadbeef/outputs/image".into(),
                },
                WorkflowOutput {
                    name: "blob".into(),
                    artifact_ref: format!("artifact:{blob_digest}"),
                },
            ],
            child_runs: vec!["wf-dl-step-1-deadbeef".into()],
            ..Default::default()
        };
        let (tx, _) = broadcast::channel(8);
        let record = Arc::new(Mutex::new(WorkflowRecord {
            owner_actor: actor_id(actor_a),
            vault_scope: None,
            state,
            events: VecDeque::new(),
            next_seq: 0,
            active_child_runs: Vec::new(),
            cancel_flag: Arc::new(AtomicBool::new(false)),
            cancel_wake: new_watchdog_wake(),
            timed_out: Arc::new(AtomicBool::new(false)),
            dispatcher,
            tx,
        }));
        {
            let mut store = runs.workflows.inner.lock().unwrap();
            store.order.push_back(wf_id.into());
            store.records.insert(wf_id.into(), record);
        }

        let mint_cap = |key: &api::machine::capability::MlDsa65Keypair| -> String {
            let token = crate::api::capability::mint(
                key,
                crate::api::capability::Grant {
                    machine: worker_id.into(),
                    action: crate::api::capability::MACHINE.into(),
                    expires: (now_ms() / 1000) + 300,
                    ..Default::default()
                },
            );
            format!("{}{}", crate::api::capability::SCHEME, token)
        };
        let cap_a = mint_cap(&key_a);
        let cap_b = mint_cap(&key_b);
        let mut app = crate::api::http::router(identity, runs);

        async fn send(
            app: &mut Router,
            uri: &str,
            auth: Option<&str>,
            range: Option<&str>,
        ) -> (StatusCode, axum::http::HeaderMap, Vec<u8>) {
            let mut builder = Request::builder().method(Method::GET).uri(uri);
            if let Some(auth) = auth {
                builder = builder.header(header::AUTHORIZATION, auth);
            }
            if let Some(range) = range {
                builder = builder.header(header::RANGE, range);
            }
            let req = builder.body(Body::empty()).unwrap();
            std::future::poll_fn(|cx| <Router as Service<Request<Body>>>::poll_ready(app, cx))
                .await
                .unwrap();
            let resp = <Router as Service<Request<Body>>>::call(app, req)
                .await
                .unwrap();
            let status = resp.status();
            let headers = resp.headers().clone();
            let body = resp
                .into_body()
                .collect()
                .await
                .unwrap()
                .to_bytes()
                .to_vec();
            (status, headers, body)
        }

        // 1. Authorized actor downloads child-run emitted output with proper Content-Type and ETag.
        let (status, headers, body) = send(
            &mut app,
            "/v1/workflows/wf-download-test/outputs/final",
            Some(&cap_a),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers.get(header::CONTENT_TYPE).unwrap(), "image/png");
        assert!(headers.get(header::ETAG).is_some());
        assert_eq!(body.as_slice(), final_png);

        // 2. Authorized actor downloads artifact-digest emitted output with magic-sniffed Content-Type.
        let (status, headers, body) = send(
            &mut app,
            "/v1/workflows/wf-download-test/outputs/blob",
            Some(&cap_a),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers.get(header::CONTENT_TYPE).unwrap(), "image/png");
        assert_eq!(body.as_slice(), blob_png);

        // 3. Range request serves 206 Partial Content.
        let (status, _headers, body) = send(
            &mut app,
            "/v1/workflows/wf-download-test/outputs/final",
            Some(&cap_a),
            Some("bytes=0-3"),
        )
        .await;
        assert_eq!(status, StatusCode::PARTIAL_CONTENT);
        assert_eq!(body.as_slice(), &final_png[..4]);

        // 4. Unknown output name, unknown workflow ID, unauthorized non-owner actor -> 404; unauth -> 401.
        let (status, _, _) = send(
            &mut app,
            "/v1/workflows/wf-download-test/outputs/missing",
            Some(&cap_a),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);

        let (status, _, _) = send(
            &mut app,
            "/v1/workflows/wf-download-test/outputs/final",
            Some(&cap_b),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);

        let (status, _, _) = send(
            &mut app,
            "/v1/workflows/wf-unknown/outputs/final",
            Some(&cap_a),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);

        let (status, _, _) = send(
            &mut app,
            "/v1/workflows/wf-download-test/outputs/final",
            None,
            None,
        )
        .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
    }

    #[test]
    fn parse_workflow_ref_ignores_plain_strings_and_bare_digests() {
        let hex = "0123456789abcdef".repeat(4);
        let bare = format!("sha256:{hex}");
        for plain in [
            "run:fast",
            "run:1",
            "run:owner/model",
            "run: describe the image cleanly",
            "artifact:latest",
            "artifact:v2",
            "attempt:1",
            "attempt:fast/step",
            bare.as_str(),
        ] {
            assert_eq!(
                parse_workflow_ref(plain).unwrap(),
                None,
                "plain string {plain:?} must not be hijacked as a workflow ref"
            );
        }

        // Valid structured refs still parse cleanly.
        assert_eq!(
            parse_workflow_ref("run:wf-1/outputs/image").unwrap(),
            Some(ParsedWorkflowRef::RunOutput {
                child_id: "wf-1".into(),
                output: "image".into(),
                index: None,
            })
        );
        assert_eq!(
            parse_workflow_ref("run:wf-1/outputs/frames/2").unwrap(),
            Some(ParsedWorkflowRef::RunOutput {
                child_id: "wf-1".into(),
                output: "frames".into(),
                index: Some(2),
            })
        );
        assert_eq!(
            parse_workflow_ref(&format!("artifact:{bare}")).unwrap(),
            Some(ParsedWorkflowRef::ArtifactDigest {
                hex: hex.clone(),
                digest: bare.clone(),
            })
        );
        assert_eq!(
            parse_workflow_ref("attempt:42/outputs/image").unwrap(),
            Some(ParsedWorkflowRef::AttemptRef(
                "attempt:42/outputs/image".into()
            ))
        );
        assert_eq!(
            parse_workflow_ref("attempt:42/image/0").unwrap(),
            Some(ParsedWorkflowRef::AttemptRef("attempt:42/image/0".into()))
        );

        // `resolve_json_inputs` leaves plain tags/checksums untouched with zero InputFiles.
        let mut payload = serde_json::json!({
            "mode": "run:fast",
            "preset": "artifact:latest",
            "retry": "attempt:1",
            "model_sha256": bare,
        });
        let before = payload.clone();
        let inputs = resolve_json_inputs(&mut payload, &|_| {
            panic!("plain JSON strings must not invoke resolver")
        })
        .unwrap();
        assert!(inputs.is_empty());
        assert_eq!(payload, before);
    }

    #[test]
    fn zero_trace_workflow_leases_preserve_shared_inputs_and_intermediates_until_exit_and_eviction()
    {
        let dir = tempfile::tempdir().unwrap();
        let key_a = api::machine::capability::MlDsa65Keypair::from_seed(&[51u8; 32]).unwrap();
        let keys = crate::api::auth::Keys::fixed(vec![key_a.verifying_key()]);
        let (_identity, runs) = test_runs_and_identity_mode(dir.path(), "wf-zt-worker", keys, true);
        let actor_a = VerifiedActor {
            public_key: key_a.verifying_key().actor_bytes(),
            owner: false,
        };
        let owner = actor_id(actor_a);
        let scope_id = "scratch:1234567890abcdef1234567890abcdef";
        runs.service
            .engine
            .sealed_vault()
            .unwrap()
            .unlock_scope(scope_id, [0x77u8; 32], &owner)
            .unwrap();

        crate::sealed_vault::within_scope(scope_id.to_owned(), || {
        // Upload a shared input artifact (without a user lease).
        let shared_bytes = b"\x89PNG\r\n\x1a\nshared-workflow-input";
        let shared_hex = tensorfs::sha256::hex(&tensorfs::sha256::digest(shared_bytes));
        let shared_digest = format!("sha256:{shared_hex}");
        let shared_obj = tensorfs::format::ObjectRef {
            sha256: shared_hex.clone(),
            length: shared_bytes.len() as u64,
        };
        runs.objects
            .carried(&owner, &shared_digest, shared_bytes)
            .unwrap();

        // Seed an unpinned terminal control run to contrast against our pinned workflow step.
        let unpinned_bytes = b"\x89PNG\r\n\x1a\nunpinned-control";
        let unpinned_digest = seed_completed_run_output(
            &runs,
            actor_a,
            "wf-zt-control-0",
            "image",
            0,
            "image/png",
            unpinned_bytes,
        );

        let wf_id = "wf-zt-test";
        let dispatcher =
            EngineRunsDispatcher::new(Arc::clone(&runs), actor_a, wf_id.into());

        // Pin active workflow lease for uploaded `artifact:sha256:...` BEFORE step 1 finishes.
        let mut req_inputs = BTreeMap::new();
        req_inputs.insert("hero".into(), format!("artifact:{shared_digest}"));
        dispatcher.pin_initial_inputs(&req_inputs);

        // Step 1 consumes `shared_digest` as an input and finishes -> Engine::finish calls
        // `release_terminal_inputs`, which must NOT unlink `shared_digest` while `wf-pin` holds it.
        let step1_req = "wf-zt-step-1-aaaa1111";
        let step1_bytes = b"\x89PNG\r\n\x1a\nstep1-intermediate";
        let step1_digest = seed_completed_run_output_with_inputs(
            &runs,
            actor_a,
            step1_req,
            "image",
            0,
            "image/png",
            step1_bytes,
            std::slice::from_ref(&shared_obj),
            vec![crate::journal::InputFile {
                input_id: "image".into(),
                digest: shared_digest.clone(),
                length: shared_bytes.len() as u64,
                media_type: "image/png".into(),
                order: 0,
            }],
        );
        assert!(
            runs.objects.stat(&owner, &shared_digest).unwrap().is_some(),
            "shared input artifact must stay pinned across step 1 completion"
        );

        let step1_hex = parse_sha256_hex(&step1_digest).unwrap();
        dispatcher.pin_active_object(step1_hex, step1_bytes.len() as u64);

        // Owner decision (2026-12-16): `ZERO_TRACE_TTL` and automatic TTL purges are deleted —
        // both unpinned completed outputs and pinned workflow intermediates remain retained across
        // sweeps until explicitly deleted or evicted under disk pressure after being marked saved.
        let _ = runs.objects.sweep();
        assert!(
            runs.objects.stat(&owner, &unpinned_digest).unwrap().is_some(),
            "terminal run outputs stay retained without TTL expiry"
        );
        assert!(
            runs.open_output(actor_a, step1_req, "image", None).is_ok(),
            "intermediate child output stays readable while workflow is active"
        );

        // Step 2 produces final output; emulate workflow success with final output pinned,
        // step 1 purged as non-emitted/superseded intermediate, and pin leases released.
        let step2_req = "wf-zt-step-2-bbbb2222";
        let final_bytes = b"\x89PNG\r\n\x1a\nfinal-emitted";
        let final_digest = seed_completed_run_output(
            &runs,
            actor_a,
            step2_req,
            "image",
            0,
            "image/png",
            final_bytes,
        );
        let emitted_refs = vec![format!("run:{step2_req}/outputs/image")];
        dispatcher.pin_emitted_outputs(&emitted_refs);
        dispatcher.purge_child_run(step1_req);
        dispatcher.release_pin_leases();

        // Shared un-emitted input & intermediate step 1 are immediately scrubbed, while final stays.
        assert!(runs.objects.stat(&owner, &shared_digest).unwrap().is_none());
        assert!(runs.objects.stat(&owner, &step1_digest).unwrap().is_none());
        assert!(runs.open_output(actor_a, step2_req, "image", None).is_ok());

        // Overwriting the same output name replaces the prior entry so superseded child runs
        // are not preserved forever.
        let (tx, _) = broadcast::channel(4);
        let mut rec = WorkflowRecord {
            owner_actor: owner.clone(),
            vault_scope: Some(scope_id.to_owned()),
            state: WorkflowState {
                id: wf_id.into(),
                status: WorkflowStatus::Running,
                ..Default::default()
            },
            events: VecDeque::new(),
            next_seq: 0,
            active_child_runs: Vec::new(),
            cancel_flag: Arc::new(AtomicBool::new(false)),
            cancel_wake: new_watchdog_wake(),
            timed_out: Arc::new(AtomicBool::new(false)),
            dispatcher: Arc::new(EngineRunsDispatcher::new(
                Arc::clone(&runs),
                actor_a,
                wf_id.into(),
            )),
            tx,
        };
        record_emitted_output(
            &mut rec,
            "final".into(),
            format!("run:{step1_req}/outputs/image"),
        );
        record_emitted_output(
            &mut rec,
            "final".into(),
            format!("run:{step2_req}/outputs/image"),
        );
        assert_eq!(rec.state.outputs.len(), 1);
        assert_eq!(
            rec.state.outputs[0].artifact_ref,
            format!("run:{step2_req}/outputs/image")
        );
        let dedup_refs: Vec<String> = rec
            .state
            .outputs
            .iter()
            .map(|o| o.artifact_ref.clone())
            .collect();
        assert!(!should_preserve_child_run(step1_req, &dedup_refs));
        assert!(should_preserve_child_run(step2_req, &dedup_refs));

        // Workflow eviction releases final output leases & child runs cleanly.
        dispatcher.purge_child_run(step2_req);
        dispatcher.release_all_leases();
        assert!(runs.objects.stat(&owner, &final_digest).unwrap().is_none());
        });
    }

    #[test]
    fn non_zero_trace_workflow_completion_and_eviction_preserves_persistent_objects() {
        let dir = tempfile::tempdir().unwrap();
        let key_a = api::machine::capability::MlDsa65Keypair::from_seed(&[61u8; 32]).unwrap();
        let keys = crate::api::auth::Keys::fixed(vec![key_a.verifying_key()]);
        let (_identity, runs) =
            test_runs_and_identity_mode(dir.path(), "wf-persist-worker", keys, false);
        assert!(!runs.service.engine.is_zero_trace());
        let actor_a = VerifiedActor {
            public_key: key_a.verifying_key().actor_bytes(),
            owner: false,
        };
        let owner = actor_id(actor_a);

        // Persistent uploaded object and completed runs stored on a non-zero-trace machine.
        let shared_bytes = b"\x89PNG\r\n\x1a\npersistent-shared-input";
        let shared_hex = tensorfs::sha256::hex(&tensorfs::sha256::digest(shared_bytes));
        let shared_digest = format!("sha256:{shared_hex}");
        let shared_obj = tensorfs::format::ObjectRef {
            sha256: shared_hex.clone(),
            length: shared_bytes.len() as u64,
        };
        runs.objects
            .carried(&owner, &shared_digest, shared_bytes)
            .unwrap();

        let step1_req = "wf-p-step-1-11111111";
        let step1_bytes = b"\x89PNG\r\n\x1a\npersistent-step1";
        let step1_digest = seed_completed_run_output_with_inputs(
            &runs,
            actor_a,
            step1_req,
            "image",
            0,
            "image/png",
            step1_bytes,
            std::slice::from_ref(&shared_obj),
            vec![crate::journal::InputFile {
                input_id: "image".into(),
                digest: shared_digest.clone(),
                length: shared_bytes.len() as u64,
                media_type: "image/png".into(),
                order: 0,
            }],
        );
        let step2_req = "wf-p-step-2-22222222";
        let final_bytes = b"\x89PNG\r\n\x1a\npersistent-final";
        let final_digest = seed_completed_run_output(
            &runs,
            actor_a,
            step2_req,
            "image",
            0,
            "image/png",
            final_bytes,
        );

        let dispatcher =
            EngineRunsDispatcher::new(Arc::clone(&runs), actor_a, "wf-persist".into());

        let mut req_inputs = BTreeMap::new();
        req_inputs.insert("hero".into(), format!("artifact:{shared_digest}"));
        dispatcher.pin_initial_inputs(&req_inputs);
        dispatcher.pin_active_object(&shared_hex, shared_bytes.len() as u64);
        dispatcher.pin_active_object(
            parse_sha256_hex(&step1_digest).unwrap(),
            step1_bytes.len() as u64,
        );
        dispatcher.pin_emitted_outputs(&[format!("run:{step2_req}/outputs/image")]);

        // Must never create workflow leases on persistent (non-zero-trace) engines.
        assert!(dispatcher.pin_leases.lock().unwrap().is_empty());
        assert!(dispatcher.out_leases.lock().unwrap().is_empty());

        // Neither completion cleanup nor eviction cleanup may delete persistent objects/runs.
        dispatcher.purge_child_run(step1_req);
        dispatcher.release_pin_leases();
        dispatcher.purge_child_run(step2_req);
        dispatcher.release_all_leases();

        assert!(runs.objects.stat(&owner, &shared_digest).unwrap().is_some());
        assert!(runs.objects.stat(&owner, &step1_digest).unwrap().is_some());
        assert!(runs.objects.stat(&owner, &final_digest).unwrap().is_some());
        assert!(runs.open_output(actor_a, step1_req, "image", None).is_ok());
        assert!(runs.open_output(actor_a, step2_req, "image", None).is_ok());
    }
}
