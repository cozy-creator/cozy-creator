//! Detached sandboxed `.wasm` workflow execution (`cozy:workflow@0.2.0` via `cozy-wasm-host`).
//!
//! Owner decision (2026-12-15, 2026-12-18):
//! - Strictly two execution paths: local HTTP/2 scripts OR compiled sandboxed `.wasm` sent to a
//!   machine for detached execution. Raw `.py`/`.sh` host `exec` is never accepted.
//! - Zero WASI capabilities (`wasi:filesystem/*`, `wasi:sockets/*`, `wasi:cli/*`, etc. are refused
//!   at `instantiate_pre` link time).
//! - Strict memory (`TrackingLimits`), deterministic fuel, and condvar-woken epoch interruption
//!   owned by the unified `cozy-wasm-host` crate (`#![forbid(unsafe_code)]`).
//! - Native-speed `cozy:media/ops@0.2.0` RAII resources (`image`, `audio`) backed by
//!   `strassen-media` with pre-decode header bounds.
//! - Local 0ms-hop `call` and bounded parallel `call-batch` dispatch into Engine's own `Runs`
//!   service, `llm-ask` & guide-backed `rewrite` via Engine runs, actor-scoped `memo-get`/`memo-put`
//!   backed by Engine's object store, RAII `artifact` resource lease release on drop, RAM-only SSE
//!   event ring buffer, cooperative cancellation & timeout propagating to active child runs, and
//!   zero-trace child-run cleanup on exit.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::io::Read as _;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use api::error::{Error, Kind};
use api::machine as v1;
use api::workflow::{
    decode_workflow_wasm, validate_workflow_id, WorkflowEvent, WorkflowEventKind, WorkflowList,
    WorkflowOutput, WorkflowRequest, WorkflowState, WorkflowStatus,
};
use cozy_wasm_host::{
    validate_output_name, ArtifactDescriptor, CallOutput, CallSpec, CancelSignal, CompiledWorkflow,
    HostError, LlmRequest, LlmResponse, LogLevel, RewriteRequest, RewriteResponse, WasmError,
    WasmSandboxConfig, WorkflowHostBackend, WorkflowRunContext, DEFAULT_MAX_BATCH_CONCURRENCY,
    DEFAULT_MAX_BATCH_SIZE, DEFAULT_MAX_FUEL, DEFAULT_MAX_MEMORY_BYTES, DEFAULT_MAX_OUTPUT_COUNT,
    DEFAULT_MAX_TABLE_ELEMENTS, DEFAULT_MAX_TOOL_CALLS,
};
use futures_util::Stream;
use tokio::sync::broadcast;

use crate::api::auth::VerifiedActor;
use crate::machine::lifecycle::Admission;
use crate::runs::{actor_id, Log as RunLog, OutputSnapshot, Runs};

/// Maximum retained recent workflows in RAM.
const MAX_RETAINED_WORKFLOWS: usize = 256;
/// Maximum RAM-only SSE events buffered per workflow.
const MAX_EVENTS_PER_WORKFLOW: usize = 4096;
/// Maximum actor-scoped memo index entries tracked in RAM per `WorkflowManager`.
const MAX_WORKFLOW_MEMO_ENTRIES: usize = 1024;
/// Prefix shared by all workflow-owned artifact leases (`wf-pin:...`, `wf-out:...`).
const WORKFLOW_LEASE_PREFIX: &str = "wf-";

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as i64)
}

/// Parse a canonical tool target (`org/package-name/function`, with first-party `_` org
/// silent/dropped when omitted) into `(package, entrypoint, release)`.
pub(crate) fn parse_tool_target(target: &str) -> Result<(String, String, Option<String>), String> {
    let trimmed = target.trim();
    if trimmed.is_empty() {
        return Err("call target must not be empty".into());
    }
    let parsed = api::target::Published::parse(trimmed).map_err(|e| e.into_message())?;
    let function = parsed.function.ok_or_else(|| {
        format!(
            "call target {trimmed:?} must include a function (expected [org/]package/function)"
        )
    })?;
    Ok((parsed.package, function, parsed.release))
}

/// Sandbox resource caps for a detached workflow execution.
#[derive(Clone, Debug)]
pub(crate) struct WorkflowLimits {
    pub(crate) max_memory_bytes: usize,
    pub(crate) max_fuel: u64,
    pub(crate) max_table_elements: usize,
    pub(crate) max_tool_calls: u32,
    pub(crate) max_outputs: usize,
    pub(crate) max_batch_size: usize,
    pub(crate) max_batch_concurrency: usize,
    pub(crate) max_retained_workflows: usize,
}

impl Default for WorkflowLimits {
    fn default() -> Self {
        Self {
            max_memory_bytes: DEFAULT_MAX_MEMORY_BYTES,
            max_fuel: DEFAULT_MAX_FUEL,
            max_table_elements: DEFAULT_MAX_TABLE_ELEMENTS,
            max_tool_calls: DEFAULT_MAX_TOOL_CALLS,
            max_outputs: DEFAULT_MAX_OUTPUT_COUNT,
            max_batch_size: DEFAULT_MAX_BATCH_SIZE,
            max_batch_concurrency: DEFAULT_MAX_BATCH_CONCURRENCY,
            max_retained_workflows: MAX_RETAINED_WORKFLOWS,
        }
    }
}

impl WorkflowLimits {
    fn to_sandbox_config(&self) -> WasmSandboxConfig {
        WasmSandboxConfig {
            max_memory_bytes: self.max_memory_bytes,
            max_fuel: self.max_fuel,
            max_table_elements: self.max_table_elements,
            max_tool_calls: self.max_tool_calls,
            max_output_count: self.max_outputs,
            max_batch_size: self.max_batch_size,
            max_batch_concurrency: self.max_batch_concurrency,
            ..WasmSandboxConfig::default()
        }
    }
}

/// Bounded actor-scoped index mapping `(actor, memo_key)` -> `sha256:<hex>` digest stored in
/// Engine's `Objects` store.
#[derive(Default)]
struct WorkflowMemoStore {
    order: VecDeque<(String, String)>,
    entries: HashMap<(String, String), String>,
}

impl WorkflowMemoStore {
    fn get(&self, actor: &str, key: &str) -> Option<String> {
        self.entries
            .get(&(actor.to_owned(), key.to_owned()))
            .cloned()
    }

    fn put(&mut self, actor: &str, key: &str, digest: String) {
        let map_key = (actor.to_owned(), key.to_owned());
        if self.entries.contains_key(&map_key) {
            self.entries.insert(map_key, digest);
            return;
        }
        while self.entries.len() >= MAX_WORKFLOW_MEMO_ENTRIES {
            if let Some(evicted) = self.order.pop_front() {
                self.entries.remove(&evicted);
            } else {
                break;
            }
        }
        self.order.push_back(map_key.clone());
        self.entries.insert(map_key, digest);
    }
}

/// Host dispatch backend invoked by a running workflow for `call`, `call-batch`, `llm-ask`,
/// `rewrite`, `memo-get`/`memo-put`, `guide`, `discover`, `emit-output`, artifact reads, and
/// RAII lease/child-run lifecycle management.
pub(crate) trait WorkflowDispatcher: Send + Sync {
    #[allow(clippy::too_many_arguments)]
    fn call_tool(
        &self,
        workflow_id: &str,
        step_index: u32,
        target: &str,
        json_input: &str,
        prior_child_runs: &[String],
        cancel_flag: &AtomicBool,
        timed_out: &AtomicBool,
        on_starting: &dyn Fn(&str) -> Result<(), String>,
    ) -> Result<(String, CallOutput), HostError>;

    #[allow(clippy::too_many_arguments)]
    fn llm_ask(
        &self,
        workflow_id: &str,
        step_index: u32,
        req: &LlmRequest,
        prior_child_runs: &[String],
        cancel_flag: &AtomicBool,
        timed_out: &AtomicBool,
        on_starting: &dyn Fn(&str) -> Result<(), String>,
    ) -> Result<LlmResponse, HostError> {
        let target = req.target();
        let (_, output) = self.call_tool(
            workflow_id,
            step_index,
            &target,
            &req.ask_input()?,
            prior_child_runs,
            cancel_flag,
            timed_out,
            on_starting,
        )?;
        Ok(LlmResponse::from_result(target, output.result_json))
    }

    #[allow(clippy::too_many_arguments)]
    fn rewrite(
        &self,
        _workflow_id: &str,
        _step_index: u32,
        _req: &RewriteRequest,
        _prior_child_runs: &[String],
        _cancel_flag: &AtomicBool,
        _timed_out: &AtomicBool,
        _on_starting: &dyn Fn(&str) -> Result<(), String>,
    ) -> Result<RewriteResponse, HostError> {
        Err(HostError::new(
            "unsupported",
            "prompt enhancement is being rebuilt in cl-1454",
            false,
        ))
    }

    fn memo_get(&self, _key: &str) -> Result<Option<Vec<u8>>, HostError> {
        Ok(None)
    }

    fn memo_put(&self, _key: &str, _value: &[u8]) -> Result<(), HostError> {
        Ok(())
    }

    fn input_artifact_descriptor(&self, raw_ref: &str) -> ArtifactDescriptor {
        ArtifactDescriptor {
            id: raw_ref.to_owned(),
            media_type: "application/octet-stream".to_owned(),
        }
    }

    fn read_artifact_bytes(
        &self,
        _child_runs: &[String],
        artifact_id: &str,
        _max_bytes: usize,
    ) -> Result<Vec<u8>, HostError> {
        Err(HostError::new(
            "artifact_unreadable",
            format!("artifact {artifact_id:?} bytes are unavailable in this dispatcher"),
            false,
        ))
    }

    fn release_artifact_lease(&self, _artifact_id: &str) {}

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

    fn pin_memo_hit_artifacts(&self, _artifacts: &[(String, String)]) {}

    fn pin_emitted_outputs(&self, _emitted_refs: &[String]) {}

    fn release_pin_leases(&self) {}

    fn release_all_leases(&self) {}

    fn child_digest_emitted(&self, _child_run_id: &str, _emitted_refs: &[String]) -> bool {
        false
    }

    fn output_media_type_hint(&self, _digest: &str) -> Option<String> {
        None
    }

    fn guide(&self, model: &str) -> Result<String, HostError> {
        let asked = model.trim();
        if asked.is_empty() {
            return serde_json::to_string(api::guides::registry())
                .map_err(|e| HostError::internal(format!("guide serialization failed: {e}")));
        }
        if let Some(found) = api::guides::find(asked) {
            return serde_json::to_string(found)
                .map_err(|e| HostError::internal(format!("guide serialization failed: {e}")));
        }
        let known: Vec<&str> = api::guides::all()
            .iter()
            .map(|g| g.lineage.as_str())
            .collect();
        Err(HostError::new(
            "guide_not_found",
            format!(
                "no guide for {asked:?}; available: {}",
                known.join(", ")
            ),
            false,
        ))
    }

    fn discover(&self, query_json: &str) -> Result<String, HostError> {
        let query: serde_json::Value = if query_json.trim().is_empty() {
            serde_json::json!({})
        } else {
            serde_json::from_str(query_json).map_err(|e| {
                HostError::invalid_input(format!("discover query is not valid JSON: {e}"))
            })?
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
    digest: String,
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

/// Real Engine dispatcher executing `call`, `call-batch`, `llm-ask`, `rewrite`, and `memo`
/// locally at 0ms hop latency against `Arc<Runs>`.
struct EngineRunsDispatcher {
    runs: Arc<Runs>,
    actor: VerifiedActor,
    workflow_id: String,
    boot_id: String,
    lease_nonce: String,
    memo_store: Arc<Mutex<WorkflowMemoStore>>,
    output_index: Mutex<WorkflowOutputIndex>,
    /// Active workflow-lifetime leases protecting inputs & intermediates until drop or completion.
    pin_leases: Mutex<HashMap<String, String>>,
    /// Emitted final output leases retained until explicit release or eviction.
    out_leases: Mutex<HashMap<String, String>>,
}

impl EngineRunsDispatcher {
    fn new(
        runs: Arc<Runs>,
        actor: VerifiedActor,
        workflow_id: String,
        memo_store: Arc<Mutex<WorkflowMemoStore>>,
    ) -> Self {
        let boot_id = runs.workflows.boot_id.clone();
        Self {
            runs,
            actor,
            workflow_id,
            boot_id,
            lease_nonce: crate::uuid::simple()[..8].to_owned(),
            memo_store,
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
        let lease_id = format!(
            "wf-{kind}:{}:{}:{}:{hex}",
            self.boot_id, self.workflow_id, self.lease_nonce
        );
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
                digest: p.digest.clone(),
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
    fn release_single_pin_lease(&self, hex: &str) {
        let lease_id = self
            .pin_leases
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(hex);
        let Some(lease_id) = lease_id else {
            return;
        };
        if !self.runs.service.engine.is_zero_trace() {
            return;
        }
        let actor_key = self.actor_lease_key();
        if let Err(err) = self
            .runs
            .service
            .engine
            .release_artifact_lease(&actor_key, &lease_id)
        {
            tracing::warn!(
                workflow = %self.workflow_id,
                lease_id = %lease_id,
                "workflow RAII artifact lease release failed: {err}"
            );
        }
    }
}

fn read_output_snapshot_bounded(
    snap: OutputSnapshot,
    max_bytes: usize,
) -> Result<Vec<u8>, HostError> {
    if snap.length > max_bytes as u64 {
        return Err(HostError::new(
            "artifact_too_large",
            format!(
                "artifact size {} bytes exceeds {max_bytes} byte limit",
                snap.length
            ),
            false,
        ));
    }
    let mut out = Vec::with_capacity((snap.length as usize).min(max_bytes));
    for (mut part, _) in snap.parts {
        let remaining = max_bytes.saturating_sub(out.len());
        let mut limited = (&mut part).take((remaining as u64) + 1);
        limited.read_to_end(&mut out).map_err(|e| {
            HostError::new("io_error", format!("failed reading artifact: {e}"), false)
        })?;
        if out.len() > max_bytes {
            return Err(HostError::new(
                "artifact_too_large",
                format!("artifact exceeds {max_bytes} byte limit"),
                false,
            ));
        }
    }
    Ok(out)
}

impl WorkflowDispatcher for EngineRunsDispatcher {
    fn call_tool(
        &self,
        workflow_id: &str,
        step_index: u32,
        target: &str,
        json_input: &str,
        prior_child_runs: &[String],
        cancel_flag: &AtomicBool,
        timed_out: &AtomicBool,
        on_starting: &dyn Fn(&str) -> Result<(), String>,
    ) -> Result<(String, CallOutput), HostError> {
        if cancel_flag.load(Ordering::Acquire) {
            return Err(HostError::cancelled());
        }
        if timed_out.load(Ordering::Acquire) {
            return Err(HostError::timed_out());
        }
        let (package, entrypoint, release) =
            parse_tool_target(target).map_err(HostError::invalid_input)?;
        let (payload, resolved_inputs) = if json_input.trim().is_empty() {
            (None, Vec::new())
        } else {
            let mut value: serde_json::Value = serde_json::from_str(json_input)
                .map_err(|e| HostError::invalid_input(format!("call input is not valid JSON: {e}")))?;
            let resolved_inputs = resolve_json_inputs(&mut value, &|parsed| {
                self.resolve_tool_input(prior_child_runs, parsed)
            })
            .map_err(HostError::invalid_input)?;
            let rewritten = if resolved_inputs.is_empty() {
                json_input.to_owned()
            } else {
                serde_json::to_string(&value).map_err(|e| {
                    HostError::internal(format!("call input serialization failed: {e}"))
                })?
            };
            let json = v1::Json::parse(rewritten)
                .map_err(|e| HostError::invalid_input(format!("call input is not valid JSON: {e}")))?;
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
        on_starting(&child_id).map_err(|msg| {
            if cancel_flag.load(Ordering::Acquire) {
                HostError::cancelled()
            } else if timed_out.load(Ordering::Acquire) {
                HostError::timed_out()
            } else {
                HostError::internal(msg)
            }
        })?;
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
        let accepted = self.runs.accept(self.actor, vec![req]).map_err(|e| {
            HostError::new(
                e.code.clone(),
                format!("call admission failed: {}", e.message),
                e.kind == Kind::Capacity || e.kind == Kind::Unavailable,
            )
        })?;
        let first = accepted
            .into_iter()
            .next()
            .ok_or_else(|| HostError::internal("call admission returned no result"))?;
        first.map_err(|e| {
            HostError::new(
                e.code.clone(),
                format!("call refused: {}", e.message),
                e.kind == Kind::Capacity || e.kind == Kind::Unavailable,
            )
        })?;

        let mut log = RunLog::default();
        loop {
            if cancel_flag.load(Ordering::Acquire) {
                let _ = self.runs.cancel(self.actor, &child_id);
                return Err(HostError::cancelled());
            }
            if timed_out.load(Ordering::Acquire) {
                let _ = self.runs.cancel(self.actor, &child_id);
                return Err(HostError::timed_out());
            }
            let events = self.runs.read(self.actor, &child_id, &mut log).map_err(|e| {
                HostError::new(e.code.clone(), format!("call read failed: {}", e.message), true)
            })?;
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
                            let mut artifacts = Vec::new();
                            for p in &outcome.outputs {
                                if p.checkpoint.is_none() {
                                    if let Some(hex) = parse_sha256_hex(&p.digest) {
                                        self.pin_active_object(hex, p.length);
                                    }
                                    artifacts.push(ArtifactDescriptor {
                                        id: canonical_run_output_ref(&child_id, &p.output, p.index),
                                        media_type: if p.media_type.is_empty() {
                                            "application/octet-stream".to_owned()
                                        } else {
                                            p.media_type.clone()
                                        },
                                    });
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
                            return Ok((
                                child_id,
                                CallOutput {
                                    result_json: response.to_string(),
                                    artifacts,
                                },
                            ));
                        }
                        "canceled" => {
                            return Err(HostError::new(
                                "cancelled",
                                format!("child run {child_id} was canceled"),
                                false,
                            ));
                        }
                        other => {
                            let (code, message) = outcome
                                .reason
                                .map(|r| (r.code, r.message))
                                .unwrap_or_else(|| {
                                    (
                                        "child_run_failed".into(),
                                        format!("child run ended with status {other}"),
                                    )
                                });
                            return Err(HostError::new(code, message, false));
                        }
                    }
                }
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    fn memo_get(&self, key: &str) -> Result<Option<Vec<u8>>, HostError> {
        let owner = actor_id(self.actor);
        let digest = self
            .memo_store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&owner, key);
        let Some(digest) = digest else {
            return Ok(None);
        };
        match self.runs.objects.read(&owner, &digest) {
            Ok(Some(bytes)) => Ok(Some(bytes)),
            Ok(None) => Ok(None),
            Err(err) => Err(HostError::new(
                "memo_read_failed",
                format!("failed to read memo object {digest}: {err}"),
                true,
            )),
        }
    }

    fn memo_put(&self, key: &str, value: &[u8]) -> Result<(), HostError> {
        let owner = actor_id(self.actor);
        let hex = tensorfs::sha256::hex_digest(value);
        let digest = format!("sha256:{hex}");
        self.runs
            .objects
            .carried(&owner, &digest, value)
            .map_err(|e| {
                HostError::new(
                    "memo_store_failed",
                    format!("failed to store memo object: {e:?}"),
                    true,
                )
            })?;
        self.pin_active_object(&hex, value.len() as u64);
        self.memo_store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .put(&owner, key, digest);
        Ok(())
    }

    fn input_artifact_descriptor(&self, raw_ref: &str) -> ArtifactDescriptor {
        let media_type = match parse_workflow_ref(raw_ref) {
            Ok(Some(ParsedWorkflowRef::ArtifactDigest { hex, .. })) => self
                .runs
                .open_object_snapshot(&actor_id(self.actor), &hex, None)
                .ok()
                .map(|snap| snap.media_type)
                .filter(|mt| !mt.is_empty())
                .unwrap_or_else(|| "application/octet-stream".to_owned()),
            _ => "application/octet-stream".to_owned(),
        };
        ArtifactDescriptor {
            id: raw_ref.to_owned(),
            media_type,
        }
    }

    fn read_artifact_bytes(
        &self,
        child_runs: &[String],
        artifact_id: &str,
        max_bytes: usize,
    ) -> Result<Vec<u8>, HostError> {
        let parsed = parse_workflow_ref(artifact_id)
            .map_err(HostError::invalid_input)?
            .ok_or_else(|| {
                HostError::invalid_input(format!("unrecognized artifact ref {artifact_id:?}"))
            })?;
        match parsed {
            ParsedWorkflowRef::RunOutput {
                child_id,
                output,
                index,
            } => {
                if !child_runs.iter().any(|c| c == &child_id) {
                    return Err(HostError::new(
                        "unauthorized_artifact",
                        format!("artifact {artifact_id:?} does not belong to this workflow"),
                        false,
                    ));
                }
                let snap = self
                    .runs
                    .open_output(self.actor, &child_id, &output, index)
                    .map_err(|e| HostError::new(e.code.clone(), e.message.clone(), false))?;
                read_output_snapshot_bounded(snap, max_bytes)
            }
            ParsedWorkflowRef::ArtifactDigest { hex, digest } => {
                let hint = self.output_media_type_hint(&digest);
                let snap = self
                    .runs
                    .open_object_snapshot(&actor_id(self.actor), &hex, hint.as_deref())
                    .map_err(|e| HostError::new(e.code.clone(), e.message.clone(), false))?;
                read_output_snapshot_bounded(snap, max_bytes)
            }
            ParsedWorkflowRef::AttemptRef(raw) => Err(HostError::invalid_input(format!(
                "cannot read executor-internal spool ref {raw:?}"
            ))),
        }
    }

    fn release_artifact_lease(&self, artifact_id: &str) {
        let Ok(Some(parsed)) = parse_workflow_ref(artifact_id) else {
            return;
        };
        match parsed {
            ParsedWorkflowRef::ArtifactDigest { hex, .. } => {
                self.release_single_pin_lease(&hex);
            }
            ParsedWorkflowRef::RunOutput {
                child_id,
                output,
                index,
            } => {
                let digest = self
                    .output_index
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .by_output
                    .get(&(child_id, output, index))
                    .map(|m| m.digest.clone());
                if let Some(hex) = digest.as_deref().and_then(parse_sha256_hex) {
                    self.release_single_pin_lease(hex);
                }
            }
            ParsedWorkflowRef::AttemptRef(_) => {}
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

    fn pin_memo_hit_artifacts(&self, artifacts: &[(String, String)]) {
        let owner = actor_id(self.actor);
        for (raw, _) in artifacts {
            match parse_workflow_ref(raw) {
                Ok(Some(ParsedWorkflowRef::RunOutput { child_id, output, index })) => {
                    if let Ok(snap) = self.runs.open_output(self.actor, &child_id, &output, index) {
                        if let Some(hex) = snap.sha256.as_deref().and_then(parse_sha256_hex) {
                            self.pin_active_object(hex, snap.length);
                        }
                    }
                }
                Ok(Some(ParsedWorkflowRef::ArtifactDigest { hex, .. })) => {
                    if let Ok(snap) = self.runs.open_object_snapshot(&owner, &hex, None) {
                        self.pin_active_object(&hex, snap.length);
                    }
                }
                _ => {}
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

    fn cancel_child_run(&self, child_run_id: &str) {
        let _ = self.runs.cancel(self.actor, child_run_id);
    }

    fn purge_child_run(&self, child_run_id: &str) {
        if !self.runs.service.engine.is_zero_trace() {
            return;
        }
        let engine = &self.runs.service.engine;
        let mut cancel_sent = false;
        loop {
            // Capture Engine's activity epoch BEFORE checking/purging so any terminal transition
            // (`Engine::finish` -> `notify_activity`) racing with our check wakes us immediately
            // without a magic elapsed-time sleep/retry loop.
            let epoch = engine.activity_epoch();
            match self.runs.purge_artifacts(self.actor, child_run_id) {
                Ok(()) => return,
                Err(e) if e.kind == Kind::NotFound => return,
                Err(e) if e.kind == Kind::Conflict => {
                    if !cancel_sent {
                        cancel_sent = true;
                        let _ = self.runs.cancel(self.actor, child_run_id);
                        continue;
                    }
                    // Stop waiting cleanly if the sealed vault scope is closing/locked or the
                    // activity cursor reached its terminal sentinel.
                    if engine.sealed_vault().is_some()
                        && !matches!(engine.active_scope(), Ok(scope) if !scope.is_closing())
                    {
                        return;
                    }
                    if epoch == u64::MAX {
                        tracing::warn!(
                            child_run = %child_run_id,
                            code = %e.code,
                            "workflow child run purge stopped before terminal settlement: {}",
                            e.message
                        );
                        return;
                    }
                    if engine.wait_activity(epoch, None) == u64::MAX {
                        return;
                    }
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

/// Internal per-workflow RAM-only state and event ring buffer.
struct WorkflowRecord {
    owner_actor: String,
    vault_scope: Option<String>,
    state: WorkflowState,
    events: VecDeque<WorkflowEvent>,
    next_seq: u64,
    active_child_runs: Vec<String>,
    /// Prior child run IDs authorized for read/chain/emit via actor-scoped memo hits.
    /// Kept separate from `state.child_runs` so zero-trace exit cleanup never purges them.
    authorized_memo_runs: BTreeSet<String>,
    cancel: CancelSignal,
    timed_out: Arc<AtomicBool>,
    dispatcher: Arc<dyn WorkflowDispatcher>,
    tx: broadcast::Sender<WorkflowEvent>,
}

impl WorkflowRecord {
    fn authorized_child_runs(&self) -> Vec<String> {
        let mut runs = self.state.child_runs.clone();
        for id in &self.authorized_memo_runs {
            if !runs.iter().any(|existing| existing == id) {
                runs.push(id.clone());
            }
        }
        runs
    }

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

/// Returns true iff `lease_id` is a `wf-pin:` / `wf-out:` lease created by this Engine boot.
fn is_current_boot_workflow_lease(lease_id: &str, boot_id: &str) -> bool {
    lease_id
        .strip_prefix("wf-pin:")
        .or_else(|| lease_id.strip_prefix("wf-out:"))
        .and_then(|rest| rest.strip_prefix(boot_id))
        .is_some_and(|rest| rest.starts_with(':'))
}

/// Reads all persisted `wf-*` `(lease_id, actor)` rows from the active journal scope without
/// touching non-workflow client leases (`lease-*`).
fn list_workflow_leases_in_current_scope(
    engine: &crate::execution::Engine,
) -> std::io::Result<Vec<(String, String)>> {
    let query_conn = |conn: &rusqlite::Connection| -> std::io::Result<Vec<(String, String)>> {
        let mut stmt = conn
            .prepare("SELECT id, actor FROM artifact_leases WHERE id GLOB 'wf-*'")
            .map_err(std::io::Error::other)?;
        let rows = stmt
            .query_map([], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
            })
            .map_err(std::io::Error::other)?;
        rows.collect::<Result<Vec<_>, _>>()
            .map_err(std::io::Error::other)
    };

    if engine.sealed_vault().is_some() {
        let snapshot: zeroize::Zeroizing<Vec<u8>> = engine.with_journal_coalesced(|j| {
            let data = j.serialize_db()?;
            Ok(zeroize::Zeroizing::new(data.to_vec()))
        })?;
        let mut conn = rusqlite::Connection::open_in_memory().map_err(std::io::Error::other)?;
        conn.deserialize_read_exact(
            rusqlite::MAIN_DB,
            std::io::Cursor::new(snapshot.as_slice()),
            snapshot.len(),
            false,
        )
        .map_err(std::io::Error::other)?;
        conn.execute_batch("PRAGMA temp_store=MEMORY; PRAGMA query_only=ON;")
            .map_err(std::io::Error::other)?;
        return query_conn(&conn);
    }

    let journal_path = engine.run_data_root().join("executions.sqlite3");
    if !journal_path.is_file() {
        return Ok(Vec::new());
    }
    let conn = rusqlite::Connection::open(&journal_path).map_err(std::io::Error::other)?;
    conn.execute_batch("PRAGMA query_only=ON;")
        .map_err(std::io::Error::other)?;
    query_conn(&conn)
}

/// Manager owning all active and recent detached `.wasm` workflows in RAM.
pub(crate) struct WorkflowManager {
    inner: Mutex<WorkflowStore>,
    memo_store: Arc<Mutex<WorkflowMemoStore>>,
    limits: WorkflowLimits,
    /// Unique per-Engine-boot token embedded in `wf-pin:` / `wf-out:` lease IDs so startup and
    /// sealed-scope unlock sweeps release only orphaned leases from earlier crashed sessions.
    boot_id: String,
    /// Scopes (`None` for unencrypted local journal, `Some(scope_id)` for sealed vault scopes)
    /// whose pre-boot orphaned `wf-*` leases have already been swept in this Engine session.
    swept_scopes: Mutex<HashSet<Option<String>>>,
}

#[derive(Default)]
struct WorkflowStore {
    order: VecDeque<String>,
    records: HashMap<String, Arc<Mutex<WorkflowRecord>>>,
    /// The machine stops ([`WorkflowManager::close`]).
    closed: bool,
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
            memo_store: Arc::new(Mutex::new(WorkflowMemoStore::default())),
            limits,
            boot_id: crate::uuid::simple()[..8].to_owned(),
            swept_scopes: Mutex::new(HashSet::new()),
        }
    }

    /// True iff `engine` currently has at least one accessible scope whose pre-boot orphaned
    /// `wf-*` leases have not yet been swept in this Engine session.
    pub(crate) fn has_unswept_scopes(&self, engine: &crate::execution::Engine) -> bool {
        let swept = self.swept_scopes.lock().unwrap_or_else(|e| e.into_inner());
        engine
            .dispatch_scopes()
            .into_iter()
            .any(|scope| !swept.contains(&scope))
    }

    /// Sweeps orphaned `wf-*` artifact leases left behind by a prior crashed Engine session in
    /// every currently accessible scope (`[None]` on unencrypted hosts, or every unlocked sealed
    /// vault scope on zero-trace rentals). Live leases created by this Engine boot and all
    /// non-workflow client leases (`lease-*`) are preserved untouched.
    pub(crate) fn sweep_stale_leases(
        &self,
        engine: &crate::execution::Engine,
    ) -> std::io::Result<usize> {
        let mut total_swept = 0usize;
        for scope in engine.dispatch_scopes() {
            match self.sweep_stale_leases_for_scope(engine, scope.as_deref()) {
                Ok(n) => total_swept += n,
                Err(err) if crate::sealed_vault::downcast_locked(&err).is_some() => continue,
                Err(err) => {
                    tracing::warn!(
                        scope = ?scope,
                        "stale workflow lease sweep failed for scope: {err}"
                    );
                }
            }
        }
        Ok(total_swept)
    }

    /// Sweeps orphaned `wf-*` artifact leases from earlier Engine sessions in a single `scope`
    /// (idempotent per scope per Engine boot).
    pub(crate) fn sweep_stale_leases_for_scope(
        &self,
        engine: &crate::execution::Engine,
        scope: Option<&str>,
    ) -> std::io::Result<usize> {
        let scope_key = scope.map(str::to_owned);
        if self
            .swept_scopes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&scope_key)
        {
            return Ok(0);
        }
        let (swept, all_ok) = crate::sealed_vault::within_scope_opt(scope, || -> std::io::Result<(usize, bool)> {
            let candidates = list_workflow_leases_in_current_scope(engine)?;
            let mut swept = 0usize;
            let mut all_ok = true;
            for (lease_id, actor_key) in candidates {
                if !lease_id.starts_with(WORKFLOW_LEASE_PREFIX)
                    || is_current_boot_workflow_lease(&lease_id, &self.boot_id)
                {
                    continue;
                }
                match engine.release_artifact_lease(&actor_key, &lease_id) {
                    Ok(crate::journal::DeleteLeaseOutcome::Deleted { .. }) => {
                        swept += 1;
                    }
                    Ok(crate::journal::DeleteLeaseOutcome::NotFound) => {}
                    Ok(crate::journal::DeleteLeaseOutcome::Forbidden) => {
                        tracing::warn!(
                            lease_id = %lease_id,
                            "stale workflow lease sweep returned forbidden"
                        );
                    }
                    Err(err) => {
                        all_ok = false;
                        tracing::warn!(
                            lease_id = %lease_id,
                            "stale workflow lease sweep release failed: {err}"
                        );
                    }
                }
            }
            Ok((swept, all_ok))
        })?;
        if all_ok {
            self.swept_scopes
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(scope_key);
        }
        if swept > 0 {
            tracing::info!(
                swept,
                scope = ?scope,
                "swept orphaned workflow artifact leases from prior Engine session"
            );
            crate::reclaim::wake_all();
        }
        Ok(swept)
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
        let scope = crate::sealed_vault::current_scope();
        if let Err(err) = self.sweep_stale_leases_for_scope(&runs.service.engine, scope.as_deref()) {
            tracing::warn!(
                scope = ?scope,
                "workflow pre-launch stale lease sweep failed: {err}"
            );
        }
        let id = resolve_workflow_id(&request.id)?;
        request.id = id.clone();
        let dispatcher: Arc<dyn WorkflowDispatcher> = Arc::new(EngineRunsDispatcher::new(
            runs,
            actor,
            id,
            Arc::clone(&self.memo_store),
        ));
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
        let compiled =
            CompiledWorkflow::from_bytes(&wasm_bytes, None, self.limits.to_sandbox_config())
                .map_err(wasm_compile_error_to_api)?;

        // Only enforce a wall-clock deadline when the caller explicitly passes `--timeout` (category b, cl-1376).
        let deadline = request
            .timeout_s
            .map(|s| Instant::now() + Duration::from_secs(s.max(1)));
        let params_json = serde_json::to_string(&request.params).map_err(|e| {
            Error::validation(
                "workflow_params_invalid",
                format!("workflow params cannot be serialized as JSON: {e}"),
            )
        })?;
        let inputs = request.inputs;
        let cancel = CancelSignal::new();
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
            authorized_memo_runs: BTreeSet::new(),
            cancel: cancel.clone(),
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
            if store.closed {
                return Err(Error::new(Kind::Unavailable, "machine_stopping", "This machine is stopping. Start the workflow again once it's back."));
            }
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
            .spawn(move || crate::sealed_vault::within_optional_scope(vault_scope.clone(), || {
                // Keep the rental/local `Lifecycle::Admission` lease alive until execution AND
                // child-run cleanup finish so a rental pod never idle-releases mid-workflow.
                let _admission = admission;
                let timeout_record = Arc::clone(&record_bg);
                let timeout_dispatcher = Arc::clone(&dispatcher_bg);
                let timeout_scope = vault_scope.clone();
                let on_timeout: Box<dyn FnOnce() + Send> = Box::new(move || {
                    crate::sealed_vault::within_optional_scope(timeout_scope, || {
                        let active = {
                            let guard = timeout_record.lock().unwrap_or_else(|e| e.into_inner());
                            guard.active_child_runs.clone()
                        };
                        for child_id in active {
                            timeout_dispatcher.cancel_child_run(&child_id);
                        }
                    });
                });
                let backend = Box::new(EngineWorkflowBackend {
                    workflow_id: id_bg.clone(),
                    inputs,
                    step_counter: AtomicU32::new(0),
                    cancel_flag: cancel.flag(),
                    timed_out: Arc::clone(&timed_out),
                    record: Arc::clone(&record_bg),
                    dispatcher: Arc::clone(&dispatcher_bg),
                });
                let run_outcome = compiled.run(
                    WorkflowRunContext {
                        workflow_id: id_bg.clone(),
                        params_json,
                        cancel,
                        timed_out: Arc::clone(&timed_out),
                        deadline,
                        on_timeout: Some(on_timeout),
                    },
                    backend,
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
                            Ok(res) => {
                                guard.state.status = WorkflowStatus::Succeeded;
                                guard.state.result = Some(res.response_json);
                                guard.state.fuel_consumed = res.fuel_consumed;
                                guard.state.finished_at_ms = Some(finished_at_ms);
                            }
                            Err(WasmError::Cancelled) => {
                                guard.state.status = WorkflowStatus::Canceled;
                                guard.state.error_code = Some("cancelled".into());
                                guard.state.error_message = Some("workflow cancelled".into());
                                guard.state.finished_at_ms = Some(finished_at_ms);
                            }
                            Err(WasmError::TimedOut) => {
                                guard.state.status = WorkflowStatus::Failed;
                                guard.state.error_code = Some("workflow_timeout".into());
                                guard.state.error_message =
                                    Some("workflow execution timed out".into());
                                guard.state.finished_at_ms = Some(finished_at_ms);
                            }
                            Err(WasmError::GuestError {
                                code, message, ..
                            }) => {
                                guard.state.status = WorkflowStatus::Failed;
                                guard.state.error_code = Some(if code.is_empty() {
                                    "wasm_guest_error".into()
                                } else {
                                    code
                                });
                                guard.state.error_message = Some(message);
                                guard.state.finished_at_ms = Some(finished_at_ms);
                            }
                            Err(err) => {
                                guard.state.status = WorkflowStatus::Failed;
                                guard.state.error_code = Some(err.code().to_owned());
                                guard.state.error_message = Some(err.to_string());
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
        let (backlog, rx, terminal) = {
            let guard = rec.lock().unwrap_or_else(|e| e.into_inner());
            let backlog: VecDeque<WorkflowEvent> = guard
                .events
                .iter()
                .filter(|ev| ev.seq > after_seq)
                .cloned()
                .collect();
            let rx = guard.tx.subscribe();
            let terminal = guard.state.status.is_terminal();
            (backlog, rx, terminal)
        };
        let last_seen = backlog.back().map(|ev| ev.seq).unwrap_or(after_seq);
        let stream = futures_util::stream::unfold(
            (rec, backlog, rx, terminal, false, last_seen),
            |(rec, mut backlog, mut rx, mut terminal, finished, mut last_seen)| async move {
                if finished {
                    return None;
                }
                if let Some(ev) = backlog.pop_front() {
                    last_seen = last_seen.max(ev.seq);
                    let is_done = matches!(ev.kind, WorkflowEventKind::Done { .. });
                    let next_finished = is_done || (terminal && backlog.is_empty());
                    return Some((Ok(ev), (rec, backlog, rx, terminal, next_finished, last_seen)));
                }
                if terminal {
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
                            return Some((
                                Ok(ev),
                                (rec, backlog, rx, terminal || is_done, is_done, last_seen),
                            ));
                        }
                        Err(broadcast::error::RecvError::Lagged(_)) => {
                            // Refill missed events from the record ring buffer so a lagged
                            // subscriber never drops `WorkflowEventKind::Done` and stalls.
                            let guard = rec.lock().unwrap_or_else(|e| e.into_inner());
                            for ev in guard.events.iter().filter(|ev| ev.seq > last_seen) {
                                backlog.push_back(ev.clone());
                            }
                            terminal |= guard.state.status.is_terminal();
                            drop(guard);
                            if let Some(ev) = backlog.pop_front() {
                                last_seen = last_seen.max(ev.seq);
                                let is_done = matches!(ev.kind, WorkflowEventKind::Done { .. });
                                let next_finished = is_done || (terminal && backlog.is_empty());
                                return Some((
                                    Ok(ev),
                                    (rec, backlog, rx, terminal, next_finished, last_seen),
                                ));
                            }
                            if terminal {
                                return None;
                            }
                        }
                        Err(broadcast::error::RecvError::Closed) => return None,
                    }
                }
            },
        );
        Ok(stream)
    }

    /// Cancel workflow `id` and propagate cancellation to every active child run.
    pub(crate) fn cancel(&self, actor: VerifiedActor, id: &str) -> Result<WorkflowState, Error> {
        let record = self.lookup(actor, id)?;
        Ok(Self::cancel_record(&record))
    }

    /// Cancels what runs, forgets every workflow and refuses another: the machine stops. A record's dispatcher holds the
    /// machine's [`Runs`], which holds this, so neither would ever be freed, nor the store they have open.
    pub(crate) fn close(&self) {
        let records = {
            let mut store = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            store.closed = true;
            store.order.clear();
            std::mem::take(&mut store.records)
        };
        for record in records.values() {
            Self::cancel_record(record);
        }
    }

    fn cancel_record(rec: &Mutex<WorkflowRecord>) -> WorkflowState {
        let (state, active_children, dispatcher, cancel) = {
            let mut guard = rec.lock().unwrap_or_else(|e| e.into_inner());
            let cancel = guard.cancel.clone();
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
            (guard.state.clone(), active, dispatcher, cancel)
        };
        cancel.cancel();
        for child_id in active_children {
            dispatcher.cancel_child_run(&child_id);
        }
        state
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
                guard.authorized_child_runs(),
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
                                digest: product.digest.clone(),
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

fn wasm_compile_error_to_api(err: WasmError) -> Error {
    match err {
        WasmError::Disabled => Error::new(
            Kind::Unavailable,
            "wasm_runtime_disabled",
            "detached .wasm workflows are disabled in this Engine build (compile with `--features wasm`)",
        ),
        WasmError::InvalidModule(msg) => Error::validation("wasm_module_invalid", msg),
        WasmError::DigestMismatch { expected, actual } => Error::validation(
            "wasm_sha256_mismatch",
            format!(".wasm SHA-256 mismatch: expected {expected}, got {actual}"),
        ),
        WasmError::Compile(msg) => Error::validation("wasm_compile_failed", msg),
        WasmError::Instantiate(msg) => Error::validation("wasm_instantiate_failed", msg),
        other => Error::internal(other.code(), other.to_string()),
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
struct CachedCallOutput {
    result_json: String,
    artifacts: Vec<(String, String)>,
}

/// Bridge connecting `cozy-wasm-host`'s `WorkflowHostBackend` to Engine's `WorkflowRecord`
/// and `WorkflowDispatcher`.
struct EngineWorkflowBackend {
    workflow_id: String,
    inputs: BTreeMap<String, String>,
    step_counter: AtomicU32,
    cancel_flag: Arc<AtomicBool>,
    timed_out: Arc<AtomicBool>,
    record: Arc<Mutex<WorkflowRecord>>,
    dispatcher: Arc<dyn WorkflowDispatcher>,
}

/// The memo entry of a call with a key: its target's and input's too, and apart from `memo-put`'s entries, whose keys hold no space.
fn call_memo(spec: &CallSpec) -> Option<String> {
    let key = spec.memo_key.as_deref()?;
    let call = serde_json::json!([key, spec.target.trim(), spec.input_json]).to_string();
    Some(format!("call {}", tensorfs::sha256::hex_digest(call.as_bytes())))
}

impl EngineWorkflowBackend {
    fn authorize_memo_hit_outputs(&self, cached: &CachedCallOutput) {
        let mut memo_runs = BTreeSet::new();
        let mut collect = |raw: &str| {
            if let Ok(Some(ParsedWorkflowRef::RunOutput { child_id, .. })) = parse_workflow_ref(raw) {
                memo_runs.insert(child_id);
            }
        };
        for (id, _) in &cached.artifacts {
            collect(id);
        }
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(&cached.result_json) {
            if let Some(outputs) = val.get("outputs").and_then(serde_json::Value::as_array) {
                for item in outputs {
                    if let Some(r) = item.get("asset_ref").and_then(serde_json::Value::as_str) {
                        collect(r);
                    }
                }
            }
        }
        if !memo_runs.is_empty() {
            self.record.lock().unwrap_or_else(|e| e.into_inner()).authorized_memo_runs.extend(memo_runs);
        }
        self.dispatcher.pin_memo_hit_artifacts(&cached.artifacts);
    }

    fn execute_one_call(&self, spec: CallSpec) -> Result<CallOutput, HostError> {
        let memo = call_memo(&spec);
        if let Some(ref key) = memo {
            if let Ok(Some(bytes)) = self.dispatcher.memo_get(key) {
                if let Ok(cached) = serde_json::from_slice::<CachedCallOutput>(&bytes) {
                    self.authorize_memo_hit_outputs(&cached);
                    return Ok(CallOutput {
                        result_json: cached.result_json,
                        artifacts: cached
                            .artifacts
                            .into_iter()
                            .map(|(id, media_type)| ArtifactDescriptor { id, media_type })
                            .collect(),
                    });
                }
            }
        }
        let step_index = self.step_counter.fetch_add(1, Ordering::Relaxed) + 1;
        let target_trimmed = spec.target.trim().to_owned();
        let rec_for_start = Arc::clone(&self.record);
        let target_for_start = target_trimmed.clone();
        let started_id: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let started_id_cb = Arc::clone(&started_id);

        let prior_child_runs = {
            let guard = self.record.lock().unwrap_or_else(|e| e.into_inner());
            guard.authorized_child_runs()
        };

        let res = self.dispatcher.call_tool(
            &self.workflow_id,
            step_index,
            &target_trimmed,
            &spec.input_json,
            &prior_child_runs,
            &self.cancel_flag,
            &self.timed_out,
            &move |run_id: &str| {
                let mut guard = rec_for_start.lock().unwrap_or_else(|e| e.into_inner());
                if guard.cancel.is_cancelled() {
                    return Err("cancelled: workflow cancellation requested".into());
                }
                if guard.timed_out.load(Ordering::Acquire) {
                    return Err("workflow_timeout: workflow deadline exceeded".into());
                }
                *started_id_cb.lock().unwrap_or_else(|e| e.into_inner()) = Some(run_id.to_owned());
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
        let (_, output) = res?;
        if let Some(ref key) = memo {
            let cached = CachedCallOutput {
                result_json: output.result_json.clone(),
                artifacts: output
                    .artifacts
                    .iter()
                    .map(|a| (a.id.clone(), a.media_type.clone()))
                    .collect(),
            };
            if let Ok(bytes) = serde_json::to_vec(&cached) {
                let _ = self.dispatcher.memo_put(key, &bytes);
            }
        }
        Ok(output)
    }

    fn execute_with_step<T>(
        &self,
        target_label: &str,
        f: impl FnOnce(u32, &[String], &dyn Fn(&str) -> Result<(), String>) -> Result<T, HostError>,
    ) -> Result<T, HostError> {
        let step_index = self.step_counter.fetch_add(1, Ordering::Relaxed) + 1;
        let rec_for_start = Arc::clone(&self.record);
        let target_for_start = target_label.to_owned();
        let started_id: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let started_id_cb = Arc::clone(&started_id);
        let prior_child_runs = {
            let guard = self.record.lock().unwrap_or_else(|e| e.into_inner());
            guard.authorized_child_runs()
        };
        let res = f(step_index, &prior_child_runs, &move |run_id: &str| {
            let mut guard = rec_for_start.lock().unwrap_or_else(|e| e.into_inner());
            if guard.cancel.is_cancelled() {
                return Err("cancelled: workflow cancellation requested".into());
            }
            if guard.timed_out.load(Ordering::Acquire) {
                return Err("workflow_timeout: workflow deadline exceeded".into());
            }
            *started_id_cb.lock().unwrap_or_else(|e| e.into_inner()) = Some(run_id.to_owned());
            guard.active_child_runs.push(run_id.to_owned());
            guard.state.child_runs.push(run_id.to_owned());
            guard.push_event(WorkflowEventKind::Step {
                target: target_for_start.clone(),
                run_id: run_id.to_owned(),
                status: "running".into(),
            });
            Ok(())
        });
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
                    target: target_label.to_owned(),
                    run_id: run_id.clone(),
                    status: final_status.into(),
                });
            }
        }
        res
    }
}

impl WorkflowHostBackend for EngineWorkflowBackend {
    fn call(&mut self, spec: CallSpec) -> Result<CallOutput, HostError> {
        self.execute_one_call(spec)
    }

    fn call_batch(
        &mut self,
        specs: Vec<CallSpec>,
        max_concurrency: usize,
    ) -> Result<Vec<Result<CallOutput, HostError>>, HostError> {
        let count = specs.len();
        if count == 0 {
            return Ok(Vec::new());
        }
        let workers = count.min(max_concurrency.max(1));
        if workers <= 1 {
            return Ok(specs
                .into_iter()
                .map(|spec| self.execute_one_call(spec))
                .collect());
        }
        let vault_scope = crate::sealed_vault::current_scope();
        let next_idx = AtomicUsize::new(0);
        let slots: Vec<Mutex<Option<Result<CallOutput, HostError>>>> =
            (0..count).map(|_| Mutex::new(None)).collect();
        let specs_ref = &specs;
        let slots_ref = &slots;
        let next_ref = &next_idx;
        let this = &*self;

        std::thread::scope(|scope| {
            for _ in 0..workers {
                let scope_clone = vault_scope.clone();
                scope.spawn(move || {
                    crate::sealed_vault::within_optional_scope(scope_clone, || loop {
                        let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                        if idx >= specs_ref.len() {
                            break;
                        }
                        let res = this.execute_one_call(specs_ref[idx].clone());
                        *slots_ref[idx].lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
                    });
                });
            }
        });

        let mut out = Vec::with_capacity(count);
        for slot in slots {
            let item = slot
                .into_inner()
                .unwrap_or_else(|e| e.into_inner())
                .unwrap_or_else(|| Err(HostError::internal("call-batch worker did not produce a result")));
            out.push(item);
        }
        Ok(out)
    }

    fn llm_ask(&mut self, req: LlmRequest) -> Result<LlmResponse, HostError> {
        let target = req.target();
        self.execute_with_step(&target, |step_index, prior_child_runs, on_starting| {
            self.dispatcher.llm_ask(
                &self.workflow_id,
                step_index,
                &req,
                prior_child_runs,
                &self.cancel_flag,
                &self.timed_out,
                on_starting,
            )
        })
    }

    fn rewrite(&mut self, req: RewriteRequest) -> Result<RewriteResponse, HostError> {
        let label = format!("rewrite:{}", req.model.trim());
        self.execute_with_step(&label, |step_index, prior_child_runs, on_starting| {
            self.dispatcher.rewrite(
                &self.workflow_id,
                step_index,
                &req,
                prior_child_runs,
                &self.cancel_flag,
                &self.timed_out,
                on_starting,
            )
        })
    }

    fn memo_get(&mut self, key: &str) -> Result<Option<Vec<u8>>, HostError> {
        self.dispatcher.memo_get(key)
    }

    fn memo_put(&mut self, key: &str, value: &[u8]) -> Result<(), HostError> {
        self.dispatcher.memo_put(key, value)
    }

    fn get_input(&mut self, name: &str) -> Option<ArtifactDescriptor> {
        let raw_ref = self.inputs.get(name)?;
        Some(self.dispatcher.input_artifact_descriptor(raw_ref))
    }

    fn read_artifact_bytes(
        &mut self,
        artifact_id: &str,
        max_bytes: usize,
    ) -> Result<Vec<u8>, HostError> {
        let child_runs = {
            let guard = self.record.lock().unwrap_or_else(|e| e.into_inner());
            guard.authorized_child_runs()
        };
        self.dispatcher
            .read_artifact_bytes(&child_runs, artifact_id, max_bytes)
    }

    fn emit_output(&mut self, name: &str, artifact_id: &str) -> Result<String, HostError> {
        let raw_ref = artifact_id.trim();
        if raw_ref.is_empty() || raw_ref.len() > 1024 {
            return Err(HostError::invalid_input(
                "artifact id must be 1..=1024 bytes",
            ));
        }
        let child_runs = {
            let guard = self.record.lock().unwrap_or_else(|e| e.into_inner());
            guard.authorized_child_runs()
        };
        let normalized_ref = self
            .dispatcher
            .normalize_emitted_ref(&child_runs, raw_ref)
            .map_err(HostError::invalid_input)?;
        let mut guard = self.record.lock().unwrap_or_else(|e| e.into_inner());
        record_emitted_output(&mut guard, name.to_owned(), normalized_ref.clone());
        Ok(normalized_ref)
    }

    fn on_artifact_dropped(&mut self, artifact_id: &str, was_emitted: bool) {
        if !was_emitted {
            self.dispatcher.release_artifact_lease(artifact_id);
        }
    }

    fn progress(&mut self, stage: String, fraction: Option<f32>, detail: Option<String>) {
        let mut guard = self.record.lock().unwrap_or_else(|e| e.into_inner());
        guard.push_event(WorkflowEventKind::Progress {
            stage,
            fraction,
            detail,
        });
    }

    fn log(&mut self, level: LogLevel, msg: String) {
        let mut guard = self.record.lock().unwrap_or_else(|e| e.into_inner());
        guard.push_event(WorkflowEventKind::Log {
            level: level.as_str().to_owned(),
            message: msg,
        });
    }

    fn discover(&mut self, query_json: &str) -> Result<String, HostError> {
        self.dispatcher.discover(query_json)
    }

    fn guide(&mut self, model: &str) -> Result<String, HostError> {
        self.dispatcher.guide(model)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine as _;

    fn owner_actor() -> VerifiedActor {
        VerifiedActor {
            public_key: [7u8; 32],
            owner: true, owns_machine: true,
        }
    }

    #[derive(Default)]
    struct MockDispatcher {
        calls: Mutex<Vec<(String, String)>>,
        canceled: Mutex<Vec<String>>,
        purged: Mutex<Vec<String>>,
        released_leases: Mutex<Vec<String>>,
        memo: Mutex<BTreeMap<String, Vec<u8>>>,
        block_until_stop: AtomicBool,
    }

    impl WorkflowDispatcher for MockDispatcher {
        fn call_tool(
            &self,
            workflow_id: &str,
            step_index: u32,
            target: &str,
            json_input: &str,
            _prior_child_runs: &[String],
            cancel_flag: &AtomicBool,
            timed_out: &AtomicBool,
            on_starting: &dyn Fn(&str) -> Result<(), String>,
        ) -> Result<(String, CallOutput), HostError> {
            let run_id = format!("{workflow_id}-mock-{step_index}");
            on_starting(&run_id).map_err(HostError::internal)?;
            self.calls
                .lock()
                .unwrap()
                .push((target.to_owned(), json_input.to_owned()));
            if self.block_until_stop.load(Ordering::Acquire) {
                while !cancel_flag.load(Ordering::Acquire) && !timed_out.load(Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(10));
                }
                return Err(HostError::cancelled());
            }
            let art_ref = format!("run:{run_id}/outputs/image");
            Ok((
                run_id.clone(),
                CallOutput {
                    result_json: serde_json::json!({
                        "run_id": run_id,
                        "status": "succeeded",
                        "asset_ref": art_ref,
                    })
                    .to_string(),
                    artifacts: vec![ArtifactDescriptor {
                        id: art_ref,
                        media_type: "image/png".into(),
                    }],
                },
            ))
        }

        fn memo_get(&self, key: &str) -> Result<Option<Vec<u8>>, HostError> {
            Ok(self.memo.lock().unwrap().get(key).cloned())
        }

        fn memo_put(&self, key: &str, value: &[u8]) -> Result<(), HostError> {
            self.memo
                .lock()
                .unwrap()
                .insert(key.to_owned(), value.to_vec());
            Ok(())
        }

        fn release_artifact_lease(&self, artifact_id: &str) {
            self.released_leases
                .lock()
                .unwrap()
                .push(artifact_id.to_owned());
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
        let mut table = cozy_wasm_host::MediaHandleTable::new();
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
  (import "cozy:workflow/host@0.2.0" (instance $wf
    (type $err_t (record (field "code" string) (field "message" string) (field "retryable" bool)))
    (export "error" (type $err (eq $err_t)))
  ))
  (alias export $wf "error" (type $werr))
  (import "wasi:filesystem/preopens@0.2.0" (instance $fs
    (export "get-directories" (func (result (list string))))
  ))
  (core module $m
    (memory (export "memory") 1)
    (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32) (i32.const 1024))
    (func (export "run") (param i32 i32) (result i32) (i32.const 0))
  )
  (core instance $i (instantiate $m))
  (alias core export $i "memory" (core memory $mem))
  (alias core export $i "cabi_realloc" (core func $realloc))
  (alias core export $i "run" (core func $c_run))
  (func (export "run") (param "params-json" string) (result (result string (error $werr)))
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
  (import "cozy:workflow/host@0.2.0" (instance $wf
    (type $err_t (record (field "code" string) (field "message" string) (field "retryable" bool)))
    (export "error" (type $err (eq $err_t)))
  ))
  (alias export $wf "error" (type $werr))
  (core module $m
    (memory (export "memory") 1)
    (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32) (i32.const 1024))
    (func (export "run") (param i32 i32) (result i32)
      (loop $spin (br $spin))
      (i32.const 0)
    )
  )
  (core instance $i (instantiate $m))
  (alias core export $i "memory" (core memory $mem))
  (alias core export $i "cabi_realloc" (core func $realloc))
  (alias core export $i "run" (core func $c_run))
  (func (export "run") (param "params-json" string) (result (result string (error $werr)))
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
  (import "cozy:workflow/host@0.2.0" (instance $wf
    (type $err_t (record (field "code" string) (field "message" string) (field "retryable" bool)))
    (export "error" (type $err (eq $err_t)))
  ))
  (alias export $wf "error" (type $werr))
  (core module $m
    (memory (export "memory") 1)
    (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32) (i32.const 1024))
    (func (export "run") (param i32 i32) (result i32)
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
  (func (export "run") (param "params-json" string) (result (result string (error $werr)))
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
  (import "cozy:workflow/host@0.2.0" (instance $wf
    (type $err_t (record (field "code" string) (field "message" string) (field "retryable" bool)))
    (export "error" (type $err (eq $err_t)))
    (type $lvl_t (enum "debug" "info" "warn" "error"))
    (export "log-level" (type $lvl (eq $lvl_t)))
    (export "artifact" (type $art (sub resource)))
    (type $spec_t (record (field "target" string) (field "input-json" string) (field "memo-key" (option string))))
    (export "call-spec" (type $spec (eq $spec_t)))
    (type $out_t (record (field "result-json" string) (field "artifacts" (list (own $art)))))
    (export "call-output" (type $out (eq $out_t)))
    (export "call" (func (param "spec" $spec) (result (result $out (error $err)))))
    (export "emit-output" (func (param "name" string) (param "art" (borrow $art)) (result (result (error $err)))))
    (export "log" (func (param "level" $lvl) (param "msg" string)))
    (export "params-json" (func (result string)))
  ))
  (alias export $wf "error" (type $werr))
  (alias export $wf "artifact" (type $wart))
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
  (alias export $wf "call" (func $f_call))
  (alias export $wf "emit-output" (func $f_emit))
  (alias export $wf "log" (func $f_log))
  (alias export $wf "params-json" (func $f_params))
  (core func $c_call (canon lower (func $f_call) (memory $mem) (realloc $realloc)))
  (core func $c_emit (canon lower (func $f_emit) (memory $mem) (realloc $realloc)))
  (core func $c_log (canon lower (func $f_log) (memory $mem)))
  (core func $c_params (canon lower (func $f_params) (memory $mem) (realloc $realloc)))
  (core func $c_drop_art (canon resource.drop $wart))
  (core instance $wf_core
    (export "call" (func $c_call))
    (export "emit-output" (func $c_emit))
    (export "log" (func $c_log))
    (export "params-json" (func $c_params))
    (export "drop-art" (func $c_drop_art))
  )
  (core module $m
    (import "mem" "memory" (memory 2))
    (import "wf" "call" (func $call_tool (param i32 i32 i32 i32 i32 i32 i32 i32)))
    (import "wf" "emit-output" (func $emit (param i32 i32 i32 i32)))
    (import "wf" "log" (func $log (param i32 i32 i32)))
    (import "wf" "params-json" (func $params_json (param i32)))
    (import "wf" "drop-art" (func $drop_art (param i32)))
    (data (i32.const 110) "step 1")
    (data (i32.const 130) "flux-2/generate")
    (data (i32.const 160) "{\"prompt\":\"hi\"}")
    (data (i32.const 190) "qwen-image-2/upscale")
    (data (i32.const 220) "{\"image\":\"draft\"}")
    (data (i32.const 250) "final")
    (data (i32.const 320) "{\"steps\":2}")
    (func (export "run") (param $p_ptr i32) (param $p_len i32) (result i32)
      (local $art1 i32)
      (local $art2 i32)
      ;; log(info=1, "step 1")
      (call $log (i32.const 1) (i32.const 110) (i32.const 6))
      ;; Step 1: call("flux-2/generate", "{\"prompt\":\"hi\"}", None)
      (call $call_tool (i32.const 130) (i32.const 15) (i32.const 160) (i32.const 15) (i32.const 0) (i32.const 0) (i32.const 0) (i32.const 2048))
      ;; Grab artifact 0 handle from call-output (retptr+12 = artifacts.ptr) and immediately drop it (RAII lease release!)
      (local.set $art1 (i32.load (i32.load (i32.const 2060))))
      (call $drop_art (local.get $art1))
      ;; Step 2: call("qwen-image-2/upscale", "{\"image\":\"draft\"}", None)
      (call $call_tool (i32.const 190) (i32.const 20) (i32.const 220) (i32.const 17) (i32.const 0) (i32.const 0) (i32.const 0) (i32.const 2112))
      (local.set $art2 (i32.load (i32.load (i32.const 2124))))
      ;; Emit artifact 2 as "final", then drop handle
      (call $emit (i32.const 250) (i32.const 5) (local.get $art2) (i32.const 2200))
      (call $drop_art (local.get $art2))
      ;; Return Ok("{\"steps\":2}")
      (i32.store8 (i32.const 4096) (i32.const 0))
      (i32.store (i32.const 4100) (i32.const 320))
      (i32.store (i32.const 4104) (i32.const 11))
      (i32.const 4096)
    )
  )
  (core instance $i (instantiate $m (with "mem" (instance $mem_inst)) (with "wf" (instance $wf_core))))
  (alias core export $i "run" (core func $c_run))
  (func (export "run") (param "params-json" string) (result (result string (error $werr)))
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
        assert_eq!(done.status, WorkflowStatus::Succeeded, "{done:?}");
        assert_eq!(done.result.as_deref(), Some(r#"{"steps":2}"#));
        assert_eq!(done.outputs.len(), 1);
        assert_eq!(done.outputs[0].name, "final");
        assert_eq!(done.child_runs, vec!["wf-chain-mock-1", "wf-chain-mock-2"]);

        let calls = mock.calls.lock().unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].0, "flux-2/generate");
        assert_eq!(calls[1].0, "qwen-image-2/upscale");

        // Step 1's un-emitted artifact handle dropped -> RAII lease release triggered immediately,
        // while emitted step 2 artifact was NOT lease-released on drop!
        let released = mock.released_leases.lock().unwrap();
        assert_eq!(*released, vec!["run:wf-chain-mock-1/outputs/image".to_owned()]);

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
  (import "cozy:workflow/host@0.2.0" (instance $wf
    (type $err_t (record (field "code" string) (field "message" string) (field "retryable" bool)))
    (export "error" (type $err (eq $err_t)))
    (export "artifact" (type $art (sub resource)))
    (type $spec_t (record (field "target" string) (field "input-json" string) (field "memo-key" (option string))))
    (export "call-spec" (type $spec (eq $spec_t)))
    (type $out_t (record (field "result-json" string) (field "artifacts" (list (own $art)))))
    (export "call-output" (type $out (eq $out_t)))
    (export "call" (func (param "spec" $spec) (result (result $out (error $err)))))
  ))
  (alias export $wf "error" (type $werr))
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
  (alias export $wf "call" (func $f_call))
  (core func $c_call (canon lower (func $f_call) (memory $mem) (realloc $realloc)))
  (core instance $wf_core (export "call" (func $c_call)))
  (core module $m
    (import "mem" "memory" (memory 2))
    (import "wf" "call" (func $call_tool (param i32 i32 i32 i32 i32 i32 i32 i32)))
    (data (i32.const 100) "flux-2/generate")
    (data (i32.const 130) "{}")
    (func (export "run") (param i32 i32) (result i32)
      (call $call_tool (i32.const 100) (i32.const 15) (i32.const 130) (i32.const 2) (i32.const 0) (i32.const 0) (i32.const 0) (i32.const 2048))
      (i32.store8 (i32.const 4096) (i32.const 0))
      (i32.store (i32.const 4100) (i32.const 130))
      (i32.store (i32.const 4104) (i32.const 2))
      (i32.const 4096)
    )
  )
  (core instance $i (instantiate $m (with "mem" (instance $mem_inst)) (with "wf" (instance $wf_core))))
  (alias core export $i "run" (core func $c_run))
  (func (export "run") (param "params-json" string) (result (result string (error $werr)))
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

        // 2. Timeout expires blocked call -> Failed with `workflow_timeout`, cancels + purges child.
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
  (import "cozy:workflow/host@0.2.0" (instance $wf
    (type $err_t (record (field "code" string) (field "message" string) (field "retryable" bool)))
    (export "error" (type $err (eq $err_t)))
  ))
  (alias export $wf "error" (type $werr))
  (core module $m
    (memory (export "memory") 1)
    (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32) (i32.const 1024))
    (data (i32.const 100) "{}")
    (func (export "run") (param i32 i32) (result i32)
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
  (func (export "run") (param "params-json" string) (result (result string (error $werr)))
    (canon lift (core func $c_run) (memory $mem) (realloc $realloc))
  )
)
"#,
        );
        let spin_wasm = wat_bytes(
            r#"
(component
  (import "cozy:workflow/host@0.2.0" (instance $wf
    (type $err_t (record (field "code" string) (field "message" string) (field "retryable" bool)))
    (export "error" (type $err (eq $err_t)))
  ))
  (alias export $wf "error" (type $werr))
  (core module $m
    (memory (export "memory") 1)
    (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32) (i32.const 1024))
    (func (export "run") (param i32 i32) (result i32) (loop $s (br $s)) (i32.const 0))
  )
  (core instance $i (instantiate $m))
  (alias core export $i "memory" (core memory $mem))
  (alias core export $i "cabi_realloc" (core func $realloc))
  (alias core export $i "run" (core func $c_run))
  (func (export "run") (param "params-json" string) (result (result string (error $werr)))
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
            owner: false, owns_machine: false,
        };
        let actor_b = VerifiedActor {
            public_key: key_b.verifying_key().actor_bytes(),
            owner: false, owns_machine: false,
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

        let dispatcher = EngineRunsDispatcher::new(
            Arc::clone(&runs),
            actor_a,
            "wf-a".into(),
            Arc::new(Mutex::new(WorkflowMemoStore::default())),
        );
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
        let owner_dispatcher = EngineRunsDispatcher::new(
            Arc::clone(&runs),
            owner_actor(),
            "wf-a".into(),
            Arc::new(Mutex::new(WorkflowMemoStore::default())),
        );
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
            owner: false, owns_machine: false,
        };
        let actor_b = VerifiedActor {
            public_key: key_b.verifying_key().actor_bytes(),
            owner: false, owns_machine: false,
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

        let dispatcher = EngineRunsDispatcher::new(
            Arc::clone(&runs),
            actor_a,
            "wf-norm".into(),
            Arc::new(Mutex::new(WorkflowMemoStore::default())),
        );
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
            owner: false, owns_machine: false,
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
            Arc::new(Mutex::new(WorkflowMemoStore::default())),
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
            authorized_memo_runs: BTreeSet::new(),
            cancel: CancelSignal::new(),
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
            owner: false, owns_machine: false,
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
        let dispatcher = EngineRunsDispatcher::new(
            Arc::clone(&runs),
            actor_a,
            wf_id.into(),
            Arc::new(Mutex::new(WorkflowMemoStore::default())),
        );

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
            authorized_memo_runs: BTreeSet::new(),
            cancel: CancelSignal::new(),
            timed_out: Arc::new(AtomicBool::new(false)),
            dispatcher: Arc::new(EngineRunsDispatcher::new(
                Arc::clone(&runs),
                actor_a,
                wf_id.into(),
                Arc::new(Mutex::new(WorkflowMemoStore::default())),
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
            owner: false, owns_machine: false,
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

        let dispatcher = EngineRunsDispatcher::new(
            Arc::clone(&runs),
            actor_a,
            "wf-persist".into(),
            Arc::new(Mutex::new(WorkflowMemoStore::default())),
        );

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

    #[test]
    fn llm_ask_and_rewrite_emit_qwen_ask_schema_keys_and_extract_texts_zero() {
        struct AskCapture(Mutex<Vec<(String, String)>>);
        impl WorkflowDispatcher for AskCapture {
            fn call_tool(
                &self, _wf: &str, _step: u32, target: &str, input_json: &str,
                _: &[String], _: &AtomicBool, _: &AtomicBool, _: &dyn Fn(&str) -> Result<(), String>,
            ) -> Result<(String, CallOutput), HostError> {
                self.0.lock().unwrap().push((target.to_owned(), input_json.to_owned()));
                let parsed: serde_json::Value = serde_json::from_str(input_json).unwrap();
                assert_eq!(target, "_/qwen3.5/ask");
                assert!(parsed.get("instructions").is_none() && parsed.get("json_schema").is_none());
                assert!(parsed.get("prompt").and_then(|v| v.as_str()).is_some());
                let body = if parsed.get("schema").is_some() {
                    assert!(parsed["schema"].is_object());
                    serde_json::json!({"run_id":"r1","status":"succeeded","result":{"texts":["{\"ok\":true}"],"finish_reason":"stop"},"outputs":[]})
                } else {
                    serde_json::json!({"run_id":"r2","status":"succeeded","result":{"texts":["{\"aspect_ratio\":\"3:4\",\"compositional_deconstruction\":{\"elements\":[{\"desc\":\"Headline\",\"bbox\":[0,0,1,1],\"text\":\"ALPINE\",\"type\":\"text\"}],\"background\":\"Alps\"},\"high_level_description\":\"Poster\"}"]},"outputs":[]})
                };
                Ok(("r".into(), CallOutput { result_json: body.to_string(), artifacts: Vec::new() }))
            }
            fn cancel_child_run(&self, _: &str) {}
            fn purge_child_run(&self, _: &str) {}
        }
        let dispatcher = AskCapture(Mutex::new(Vec::new()));
        let (cancel, timed_out) = (AtomicBool::new(false), AtomicBool::new(false));
        let ask_req = LlmRequest {
            model: None,
            system: Some("Be strict.".into()),
            prompt: "Judge image".into(),
            images: vec!["artifact:sha256:0000000000000000000000000000000000000000000000000000000000000001".into()],
            max_tokens: Some(128),
            temperature: Some(0.0),
            json_schema: Some(r#"{"type":"object","properties":{"ok":{"type":"boolean"}}}"#.into()),
        };
        let ask_resp = dispatcher.llm_ask("wf-llm", 1, &ask_req, &[], &cancel, &timed_out, &|_| Ok(())).expect("llm_ask");
        assert_eq!((ask_resp.text.as_str(), ask_resp.finish_reason.as_deref()), (r#"{"ok":true}"#, Some("stop")));
        let sent_ask: serde_json::Value = serde_json::from_str(&dispatcher.0.lock().unwrap()[0].1).unwrap();
        assert_eq!((&sent_ask["prompt"], sent_ask["images"].as_array().unwrap().len(), &sent_ask["schema"]["type"]), (&serde_json::json!("Judge image"), 1, &serde_json::json!("object")));

        let rw_req = RewriteRequest { prompt: "vintage poster ALPINE".into(), model: "ideogram-4-6".into(), dialect: None, style: None };
        let rw_err = dispatcher.rewrite("wf-llm", 2, &rw_req, &[], &cancel, &timed_out, &|_| Ok(())).expect_err("legacy rewrite disabled in cl-1454");
        assert_eq!(rw_err.code, "unsupported");
        assert!(rw_err.message.contains("cl-1454"));
    }

    #[test]
    fn memo_hit_authorizes_earlier_child_artifact_for_read_and_emit_without_purging() {
        let dir = tempfile::tempdir().unwrap();
        let keys = crate::api::auth::Keys::read(vec![], || Ok(crate::api::auth::HomeKeys { keys: vec![], tiers: HashMap::new() }), || [(0, None); 2]).unwrap();
        let (_id, runs) = test_runs_and_identity(dir.path(), "wf-memo-worker", keys);
        let actor_a = owner_actor();
        let (prior_child, foreign_child, payload_bytes) = ("wf1-step-1-aaaa1111", "wf-foreign-step-1-bbbb2222", b"\x89PNG\r\n\x1a\nmemo-hit-image");
        seed_completed_run_output(&runs, actor_a, prior_child, "image", 0, "image/png", payload_bytes);
        seed_completed_run_output(&runs, actor_a, foreign_child, "image", 0, "image/png", b"foreign");

        let memo_store = Arc::new(Mutex::new(WorkflowMemoStore::default()));
        let prior_ref = format!("run:{prior_child}/outputs/image");
        let cached = CachedCallOutput {
            result_json: serde_json::json!({"run_id": prior_child, "status": "succeeded", "result": {}, "outputs": [{"output": "image", "index": 0, "asset_ref": prior_ref}]}).to_string(),
            artifacts: vec![(prior_ref.clone(), "image/png".into())],
        };
        let dispatcher: Arc<dyn WorkflowDispatcher> = Arc::new(EngineRunsDispatcher::new(Arc::clone(&runs), actor_a, "wf-memo-2".into(), Arc::clone(&memo_store)));
        let call = |target: &str, input: &str| CallSpec { target: target.into(), input_json: input.into(), memo_key: Some("shared-step-key".into()) };
        let entry = serde_json::to_vec(&cached).unwrap();
        dispatcher.memo_put(&call_memo(&call("_/flux-2/image", "{}")).unwrap(), &entry).unwrap();
        dispatcher.memo_put("own-key", &entry).unwrap();

        let (tx, _) = broadcast::channel(8);
        let record = Arc::new(Mutex::new(WorkflowRecord {
            owner_actor: actor_id(actor_a), vault_scope: None,
            state: WorkflowState { id: "wf-memo-2".into(), status: WorkflowStatus::Running, ..Default::default() },
            events: VecDeque::new(), next_seq: 0, active_child_runs: Vec::new(), authorized_memo_runs: BTreeSet::new(),
            cancel: CancelSignal::new(), timed_out: Arc::new(AtomicBool::new(false)), dispatcher: Arc::clone(&dispatcher), tx,
        }));
        let mut backend = EngineWorkflowBackend {
            workflow_id: "wf-memo-2".into(), inputs: BTreeMap::new(), step_counter: AtomicU32::new(0),
            cancel_flag: Arc::new(AtomicBool::new(false)), timed_out: Arc::new(AtomicBool::new(false)),
            record: Arc::clone(&record), dispatcher,
        };

        assert_eq!(backend.read_artifact_bytes(&prior_ref, 4096).unwrap_err().code, "unauthorized_artifact");
        // The same key on another target or input is another call, and `memo-put` answers none.
        for other in [call("_/flux-2/edit", "{}"), call("_/flux-2/image", r#"{"seed":2}"#), CallSpec { memo_key: Some("own-key".into()), ..call("_/flux-2/image", "{}") }] {
            backend.call(other).expect_err("no such call was kept");
        }
        let called = record.lock().unwrap().state.child_runs.len();
        assert_eq!(backend.read_artifact_bytes(&prior_ref, 4096).unwrap_err().code, "unauthorized_artifact");
        let out = backend.call(call("_/flux-2/image", "{}")).expect("memo hit");
        assert_eq!(out.artifacts[0].id, prior_ref);
        assert_eq!(record.lock().unwrap().state.child_runs.len(), called);
        assert_eq!(backend.read_artifact_bytes(&prior_ref, 4096).expect("memo-hit read"), payload_bytes);
        assert_eq!(backend.emit_output("hero", &prior_ref).expect("memo-hit emit"), prior_ref);
        assert_eq!(backend.read_artifact_bytes(&format!("run:{foreign_child}/outputs/image"), 4096).unwrap_err().code, "unauthorized_artifact");
    }

    #[test]
    fn orphaned_workflow_leases_from_crashed_engine_are_swept_on_restart_in_sealed_vault() {
        let dir = tempfile::tempdir().unwrap();
        let key_a = api::machine::capability::MlDsa65Keypair::from_seed(&[73u8; 32]).unwrap();
        let actor_a = VerifiedActor {
            public_key: key_a.verifying_key().actor_bytes(),
            owner: false, owns_machine: false,
        };
        let owner = actor_id(actor_a);
        let actor_key = crate::private_io::resource_key(&owner);
        let scope_id = "scratch:11223344556677881122334455667788";
        let scope_key = [0x42u8; 32];

        let pin_bytes = b"\x89PNG\r\n\x1a\norphaned-wf-pin";
        let pin_hex = tensorfs::sha256::hex(&tensorfs::sha256::digest(pin_bytes));
        let pin_digest = format!("sha256:{pin_hex}");
        let pin_obj = tensorfs::format::ObjectRef {
            sha256: pin_hex.clone(),
            length: pin_bytes.len() as u64,
        };

        let out_bytes = b"\x89PNG\r\n\x1a\norphaned-wf-out";
        let out_hex = tensorfs::sha256::hex(&tensorfs::sha256::digest(out_bytes));
        let out_digest = format!("sha256:{out_hex}");

        let client_bytes = b"\x89PNG\r\n\x1a\nclient-leased-keep";
        let client_hex = tensorfs::sha256::hex(&tensorfs::sha256::digest(client_bytes));
        let client_digest = format!("sha256:{client_hex}");
        let client_obj = tensorfs::format::ObjectRef {
            sha256: client_hex.clone(),
            length: client_bytes.len() as u64,
        };

        let legacy_lease_id = format!("wf-pin:legacy-wf:deadbeef:{pin_hex}");
        let client_lease_id = "lease-client-keep-1";

        // Boot #1: workflow pins objects and Engine crashes/restarts without releasing wf-* leases.
        let (pin_lease_id, out_lease_id) = {
            let keys1 = crate::api::auth::Keys::fixed(vec![key_a.verifying_key()]);
            let (identity1, runs1) =
                test_runs_and_identity_mode(dir.path(), "wf-crash-boot", keys1, true);
            runs1
                .service
                .engine
                .sealed_vault()
                .unwrap()
                .unlock_scope(scope_id, scope_key, &owner)
                .unwrap();

            let lease_ids = crate::sealed_vault::within_scope(scope_id.to_owned(), || {
                runs1.objects.carried(&owner, &pin_digest, pin_bytes).unwrap();
                runs1.objects.carried(&owner, &out_digest, out_bytes).unwrap();
                runs1
                    .objects
                    .carried(&owner, &client_digest, client_bytes)
                    .unwrap();

                let dispatcher1 = EngineRunsDispatcher::new(
                    Arc::clone(&runs1),
                    actor_a,
                    "wf-crashed-1".into(),
                    Arc::new(Mutex::new(WorkflowMemoStore::default())),
                );
                dispatcher1.pin_active_object(&pin_hex, pin_bytes.len() as u64);
                dispatcher1.pin_final_object(&out_hex, out_bytes.len() as u64);
                let pin_id = dispatcher1
                    .pin_leases
                    .lock()
                    .unwrap()
                    .get(&pin_hex)
                    .unwrap()
                    .clone();
                let out_id = dispatcher1
                    .out_leases
                    .lock()
                    .unwrap()
                    .get(&out_hex)
                    .unwrap()
                    .clone();

                // Also persist a pre-boot-token legacy `wf-pin:` lease and a non-workflow client lease.
                let now = now_ms();
                runs1
                    .service
                    .engine
                    .with_journal(|j| {
                        j.create_artifact_lease(&legacy_lease_id, &actor_key, &pin_obj, i64::MAX, now)
                    })
                    .unwrap();
                runs1
                    .service
                    .engine
                    .with_journal(|j| {
                        j.create_artifact_lease(client_lease_id, &actor_key, &client_obj, i64::MAX, now)
                    })
                    .unwrap();

                (pin_id, out_id)
            });

            // Simulate crash/restart without calling `release_pin_leases` or `release_all_leases`.
            runs1.service.force_stop().unwrap();
            drop(runs1);
            drop(identity1);
            lease_ids
        };

        // Boot #2: fresh Engine & WorkflowManager unlock the scope and sweep stale wf-* leases.
        let keys2 = crate::api::auth::Keys::fixed(vec![key_a.verifying_key()]);
        let (_identity2, runs2) =
            test_runs_and_identity_mode(dir.path(), "wf-crash-boot", keys2, true);
        runs2
            .service
            .engine
            .sealed_vault()
            .unwrap()
            .unlock_scope(scope_id, scope_key, &owner)
            .unwrap();

        crate::sealed_vault::within_scope(scope_id.to_owned(), || {
            // Confirm all three orphaned Boot #1 workflow leases survived restart in `journal.czvb1`.
            assert!(runs2
                .service
                .engine
                .read_journal(|j| j.get_artifact_lease(&pin_lease_id))
                .unwrap()
                .is_some());
            assert!(runs2
                .service
                .engine
                .read_journal(|j| j.get_artifact_lease(&out_lease_id))
                .unwrap()
                .is_some());
            assert!(runs2
                .service
                .engine
                .read_journal(|j| j.get_artifact_lease(&legacy_lease_id))
                .unwrap()
                .is_some());

            // Create a live Boot #2 workflow lease BEFORE sweeping to prove current-boot pins are safe.
            let live_bytes = b"\x89PNG\r\n\x1a\nlive-boot2-pin";
            let live_hex = tensorfs::sha256::hex(&tensorfs::sha256::digest(live_bytes));
            let live_digest = format!("sha256:{live_hex}");
            runs2
                .objects
                .carried(&owner, &live_digest, live_bytes)
                .unwrap();
            let dispatcher2 = EngineRunsDispatcher::new(
                Arc::clone(&runs2),
                actor_a,
                "wf-live-2".into(),
                Arc::new(Mutex::new(WorkflowMemoStore::default())),
            );
            dispatcher2.pin_active_object(&live_hex, live_bytes.len() as u64);
            let live_lease_id = dispatcher2
                .pin_leases
                .lock()
                .unwrap()
                .get(&live_hex)
                .unwrap()
                .clone();

            assert!(runs2.workflows.has_unswept_scopes(&runs2.service.engine));
            let swept = runs2
                .workflows
                .sweep_stale_leases(&runs2.service.engine)
                .unwrap();
            assert_eq!(swept, 3, "must sweep all 3 orphaned Boot #1 workflow leases");
            assert!(!runs2.workflows.has_unswept_scopes(&runs2.service.engine));
            assert_eq!(
                runs2
                    .workflows
                    .sweep_stale_leases(&runs2.service.engine)
                    .unwrap(),
                0,
                "repeat sweep must be an idempotent no-op"
            );

            // Orphaned workflow leases and their unreferenced blobs are gone.
            assert!(runs2
                .service
                .engine
                .read_journal(|j| j.get_artifact_lease(&pin_lease_id))
                .unwrap()
                .is_none());
            assert!(runs2
                .service
                .engine
                .read_journal(|j| j.get_artifact_lease(&out_lease_id))
                .unwrap()
                .is_none());
            assert!(runs2
                .service
                .engine
                .read_journal(|j| j.get_artifact_lease(&legacy_lease_id))
                .unwrap()
                .is_none());
            assert!(runs2.objects.stat(&owner, &pin_digest).unwrap().is_none());
            assert!(runs2.objects.stat(&owner, &out_digest).unwrap().is_none());

            // Non-workflow client lease and current-boot live workflow lease remain intact.
            assert!(runs2
                .service
                .engine
                .read_journal(|j| j.get_artifact_lease(client_lease_id))
                .unwrap()
                .is_some());
            assert!(runs2.objects.stat(&owner, &client_digest).unwrap().is_some());
            assert!(runs2
                .service
                .engine
                .read_journal(|j| j.get_artifact_lease(&live_lease_id))
                .unwrap()
                .is_some());
            assert!(runs2.objects.stat(&owner, &live_digest).unwrap().is_some());
        });

        runs2.service.force_stop().unwrap();
    }

    #[test]
    fn wire_runs_sweeps_orphaned_workflow_leases_on_unencrypted_startup() {
        let dir = tempfile::tempdir().unwrap();
        let engine_dir = dir.path().join("engine");
        let generations = engine_dir.join("generations");
        let store_dir = dir.path().join("store");
        std::fs::create_dir_all(&generations).unwrap();
        std::fs::create_dir_all(&store_dir).unwrap();

        let key_a = api::machine::capability::MlDsa65Keypair::from_seed(&[75u8; 32]).unwrap();
        let actor_a = VerifiedActor {
            public_key: key_a.verifying_key().actor_bytes(),
            owner: false, owns_machine: false,
        };
        let owner = actor_id(actor_a);
        let actor_key = crate::private_io::resource_key(&owner);

        let wf_bytes = b"orphaned-local-wf-pin";
        let wf_hex = tensorfs::sha256::hex(&tensorfs::sha256::digest(wf_bytes));
        let wf_digest = format!("sha256:{wf_hex}");
        let wf_obj = tensorfs::format::ObjectRef {
            sha256: wf_hex.clone(),
            length: wf_bytes.len() as u64,
        };

        let keep_bytes = b"client-local-lease";
        let keep_hex = tensorfs::sha256::hex(&tensorfs::sha256::digest(keep_bytes));
        let keep_digest = format!("sha256:{keep_hex}");
        let keep_obj = tensorfs::format::ObjectRef {
            sha256: keep_hex.clone(),
            length: keep_bytes.len() as u64,
        };

        let stale_wf_lease = format!("wf-pin:crashed0:wf-old:deadbeef:{wf_hex}");
        let keep_client_lease = "lease-client-keep-2";

        {
            let store1 = crate::storage::open(&store_dir).unwrap();
            let service1 = crate::service::Service::open_with_zero_trace(
                &engine_dir,
                &generations,
                1,
                store1,
                false,
                false,
            )
            .unwrap();
            let objects1 = crate::objects::Objects::new(service1.engine.clone());
            objects1.carried(&owner, &wf_digest, wf_bytes).unwrap();
            objects1.carried(&owner, &keep_digest, keep_bytes).unwrap();
            let now = now_ms();
            service1
                .engine
                .with_journal(|j| {
                    j.create_artifact_lease(&stale_wf_lease, &actor_key, &wf_obj, i64::MAX, now)
                })
                .unwrap();
            service1
                .engine
                .with_journal(|j| {
                    j.create_artifact_lease(keep_client_lease, &actor_key, &keep_obj, i64::MAX, now)
                })
                .unwrap();
            service1.force_stop().unwrap();
        }

        // Boot #2 via `serve::wire_runs` automatically sweeps orphaned `wf-*` leases at startup.
        let store2 = crate::storage::open(&store_dir).unwrap();
        let origin2 = crate::origin::Machine::new(store2.clone(), None).unwrap();
        let service2 = crate::service::Service::open_with_zero_trace(
            &engine_dir,
            &generations,
            1,
            store2,
            false,
            false,
        )
        .unwrap();
        let runs2 = crate::serve::wire_runs(&origin2, &service2, None).unwrap();

        assert!(
            runs2
                .service
                .engine
                .read_journal(|j| j.get_artifact_lease(&stale_wf_lease))
                .unwrap()
                .is_none(),
            "wire_runs startup sweep must delete orphaned wf-* lease"
        );
        assert!(
            runs2
                .service
                .engine
                .read_journal(|j| j.get_artifact_lease(keep_client_lease))
                .unwrap()
                .is_some(),
            "wire_runs startup sweep must preserve non-workflow client leases"
        );

        runs2.service.force_stop().unwrap();
    }

    #[test]
    fn purge_child_run_waits_for_terminal_activity_notification_and_purges() {
        let dir = tempfile::tempdir().unwrap();
        let key_a = api::machine::capability::MlDsa65Keypair::from_seed(&[74u8; 32]).unwrap();
        let keys = crate::api::auth::Keys::fixed(vec![key_a.verifying_key()]);
        let (_identity, runs) =
            test_runs_and_identity_mode(dir.path(), "wf-purge-wait-worker", keys, true);
        let actor_a = VerifiedActor {
            public_key: key_a.verifying_key().actor_bytes(),
            owner: false, owns_machine: false,
        };
        let owner = actor_id(actor_a);
        let scope_id = "scratch:abcdef0123456789abcdef0123456789";
        runs.service
            .engine
            .sealed_vault()
            .unwrap()
            .unlock_scope(scope_id, [0x55u8; 32], &owner)
            .unwrap();

        let (done_tx, done_rx) = std::sync::mpsc::channel();
        crate::sealed_vault::within_scope(scope_id.to_owned(), || {
            let input_bytes = b"\x89PNG\r\n\x1a\npurge-wait-input";
            let input_hex = tensorfs::sha256::hex(&tensorfs::sha256::digest(input_bytes));
            let input_digest = format!("sha256:{input_hex}");
            let input_obj = tensorfs::format::ObjectRef {
                sha256: input_hex.clone(),
                length: input_bytes.len() as u64,
            };
            runs.objects
                .carried(&owner, &input_digest, input_bytes)
                .unwrap();

            let child_req_id = "wf-purge-active-child-1";
            let req_digest = format!(
                "sha256:{}",
                tensorfs::sha256::hex(&tensorfs::sha256::digest(child_req_id.as_bytes()))
            );
            let invocation = crate::journal::Invocation {
                package: "test/pkg".into(),
                entrypoint: "generate".into(),
                inputs: vec![crate::journal::InputFile {
                    input_id: "image".into(),
                    digest: input_digest.clone(),
                    length: input_bytes.len() as u64,
                    media_type: "image/png".into(),
                    order: 0,
                }],
                ..Default::default()
            };
            let accepting = crate::journal::Accepting {
                id: child_req_id,
                digest: &req_digest,
                invocation: invocation.clone(),
                objects: std::slice::from_ref(&input_obj),
                spec: b"{}",
            };
            let (record, created) = runs
                .service
                .engine
                .accept_runs(&owner, vec![accepting], false)
                .unwrap()
                .into_iter()
                .next()
                .unwrap()
                .unwrap();
            assert!(created);
            let exec_id = record.id;
            // Transition the accepted run out of `PREPARING` (clearing acceptance ownership in
            // `engine.owned`) so `dispatch_managed` can claim and supervise it.
            runs.service
                .engine
                .bind_prepared(
                    &exec_id,
                    invocation,
                    "",
                    crate::journal::CallMemo::default(),
                    None,
                )
                .unwrap();

            let (started_tx, started_rx) = std::sync::mpsc::channel();
            let cancel_seen = Arc::new(AtomicBool::new(false));
            let cancel_seen_bg = Arc::clone(&cancel_seen);
            assert!(runs
                .service
                .engine
                .dispatch_managed(&exec_id, 0, move |engine, id| {
                    let _ = started_tx.send(());
                    loop {
                        let epoch = engine.activity_epoch();
                        if engine.is_canceled(&id) {
                            cancel_seen_bg.store(true, Ordering::Release);
                            // Brief settle delay so `purge_child_run` genuinely blocks on
                            // `wait_activity` and wakes on `finish_stopped`'s `notify_activity`.
                            std::thread::sleep(Duration::from_millis(50));
                            engine.finish_stopped(&id)?;
                            let _ = done_tx.send(());
                            return Ok(());
                        }
                        if engine.wait_activity(epoch, None) == u64::MAX {
                            let _ = done_tx.send(());
                            return Ok(());
                        }
                    }
                })
                .unwrap());

            started_rx.recv().unwrap();

            let dispatcher = EngineRunsDispatcher::new(
                Arc::clone(&runs),
                actor_a,
                "wf-purge-wait".into(),
                Arc::new(Mutex::new(WorkflowMemoStore::default())),
            );
            dispatcher.purge_child_run(child_req_id);

            assert!(
                cancel_seen.load(Ordering::Acquire),
                "purge_child_run must cancel active child run and wait for terminal notification"
            );
            let state_err = runs.state(actor_a, child_req_id).unwrap_err();
            assert_eq!(state_err.kind, Kind::NotFound);
            assert!(runs.objects.stat(&owner, &input_digest).unwrap().is_none());
        });

        let _ = done_rx.recv();
        runs.service.force_stop().unwrap();
    }

    #[tokio::test]
    async fn follow_on_terminal_workflow_drains_multi_event_backlog_and_terminates() {
        use futures_util::StreamExt as _;
        let manager = WorkflowManager::new();
        let actor = owner_actor();
        let dispatcher: Arc<dyn WorkflowDispatcher> = Arc::new(MockDispatcher::default());
        let (tx, _) = broadcast::channel(8);
        let mut rec = WorkflowRecord {
            owner_actor: actor_id(actor),
            vault_scope: None,
            state: WorkflowState {
                id: "wf-term-backlog".into(),
                name: "test.wasm".into(),
                status: WorkflowStatus::Succeeded,
                wasm_sha256: "a".repeat(64),
                started_at_ms: 100,
                finished_at_ms: Some(200),
                ..Default::default()
            },
            events: VecDeque::new(),
            next_seq: 0,
            active_child_runs: Vec::new(),
            authorized_memo_runs: BTreeSet::new(),
            cancel: CancelSignal::new(),
            timed_out: Arc::new(AtomicBool::new(false)),
            dispatcher,
            tx,
        };
        rec.push_event(WorkflowEventKind::Step {
            target: "m/f".into(),
            run_id: "r1".into(),
            status: "running".into(),
        });
        rec.push_event(WorkflowEventKind::Step {
            target: "m/f".into(),
            run_id: "r2".into(),
            status: "completed".into(),
        });
        {
            let mut store = manager.inner.lock().unwrap();
            store.order.push_back("wf-term-backlog".into());
            store
                .records
                .insert("wf-term-backlog".into(), Arc::new(Mutex::new(rec)));
        }
        // Even with >= 2 non-Done backlog events on a terminal workflow, `follow` must drain
        // all of them and terminate cleanly rather than clearing `terminal` and stalling.
        let mut stream = Box::pin(manager.follow(actor, "wf-term-backlog", 0).unwrap());
        let mut seqs = Vec::new();
        let finished = tokio::time::timeout(Duration::from_secs(2), async {
            while let Some(item) = stream.next().await {
                seqs.push(item.unwrap().seq);
            }
        })
        .await;
        assert!(finished.is_ok(), "terminal workflow stream must not hang");
        assert_eq!(seqs, vec![1, 2]);
    }

    #[tokio::test]
    async fn follow_after_broadcast_lag_refills_without_duplicates_and_reaches_done() {
        use futures_util::StreamExt as _;
        let manager = WorkflowManager::new();
        let actor = owner_actor();
        let dispatcher: Arc<dyn WorkflowDispatcher> = Arc::new(MockDispatcher::default());
        // Tiny broadcast capacity (2) so pushing 4 events before polling guarantees `RecvError::Lagged`.
        let (tx, _) = broadcast::channel(2);
        let mut rec = WorkflowRecord {
            owner_actor: actor_id(actor),
            vault_scope: None,
            state: WorkflowState {
                id: "wf-lag-dedup".into(),
                name: "test.wasm".into(),
                status: WorkflowStatus::Running,
                wasm_sha256: "b".repeat(64),
                started_at_ms: 100,
                ..Default::default()
            },
            events: VecDeque::new(),
            next_seq: 0,
            active_child_runs: Vec::new(),
            authorized_memo_runs: BTreeSet::new(),
            cancel: CancelSignal::new(),
            timed_out: Arc::new(AtomicBool::new(false)),
            dispatcher,
            tx,
        };
        rec.push_event(WorkflowEventKind::Status {
            state: rec.state.clone(),
        });
        let rec = Arc::new(Mutex::new(rec));
        {
            let mut store = manager.inner.lock().unwrap();
            store.order.push_back("wf-lag-dedup".into());
            store
                .records
                .insert("wf-lag-dedup".into(), Arc::clone(&rec));
        }

        // Subscribe at seq 1 (so backlog is empty and subscriber sits on `rx`), then overflow `tx`.
        let mut stream = Box::pin(manager.follow(actor, "wf-lag-dedup", 1).unwrap());
        {
            let mut guard = rec.lock().unwrap();
            for step in 2..=5 {
                guard.push_event(WorkflowEventKind::Step {
                    target: "m/f".into(),
                    run_id: format!("r-{step}"),
                    status: "running".into(),
                });
            }
        }
        // Drain refilled events 2..=5, then push seq 6 (`Done`) after lag recovery so `rx` is polled again.
        let mut seqs = Vec::new();
        for _ in 0..4 {
            let ev = tokio::time::timeout(Duration::from_secs(2), stream.next())
                .await
                .expect("lagged refill must not hang")
                .expect("expected refilled event")
                .unwrap();
            seqs.push(ev.seq);
        }
        {
            let mut guard = rec.lock().unwrap();
            guard.state.status = WorkflowStatus::Succeeded;
            guard.state.finished_at_ms = Some(200);
            let final_state = guard.state.clone();
            guard.push_event(WorkflowEventKind::Done { state: final_state });
        }
        let finished = tokio::time::timeout(Duration::from_secs(2), async {
            while let Some(item) = stream.next().await {
                seqs.push(item.unwrap().seq);
            }
        })
        .await;
        assert!(finished.is_ok(), "post-lag Done must terminate stream");
        assert_eq!(
            seqs,
            vec![2, 3, 4, 5, 6],
            "refilled backlog must update last_seen so broadcast tail never duplicates seqs"
        );
    }
}
