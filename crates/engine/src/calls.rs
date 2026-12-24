//! Child calls. Every call an attempt makes to a callable of
//! its environment arrives on the seam (`child_call`) and becomes a run of its own,
//! `<parent>/<call_index>`, under the parent's signer: same records, dispatched like any run,
//! canceled with the parent. A child's result and files reach the parent through the seam
//! (`state`), its files copied into the parent's spool. A memoized child's success is held when
//! it completes, whatever its parent then does: a parent canceled or failed and run again finds
//! its finished calls answered.
use crate::{
    catalog::HeldGeneration,
    device_executor::{Answer, ByteGrant, CallInterface, CallProgress, Frame, ModelNeed, ModelPrefetch, Request},
    execution::Engine,
    journal::{Execution, Failure, InputFile, State},
    runs::Runs,
    sealed_vault::RunKey,
    service::Service,
};
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    fs::{self, File},
    io::{self, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Condvar, Mutex, Weak,
    },
};

/// Explicit refusal reason returned by `Engine::calls` for `degree >= 1` GPU parents until
/// `Pool::release` actually releases and reacquires the scheduler lane (`review-5400-delta` A1).
const GPU_PARENT_SUSPENSION_UNSUPPORTED: &str =
    "GPU parent suspension is not yet supported by Pool::release; run parent deviceless or on separate GPU";

/// Live GPU lane/grant accounting across parents participating in child-wait suspension (`cr-444`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GpuGrantCounters {
    pub active_grants: u64,
    pub suspended_grants: u64,
    pub active_pinned_bytes: u64,
    pub suspended_pinned_bytes: u64,
    pub release_count: u64,
    pub reacquire_count: u64,
    pub refused_count: u64,
}

#[derive(Debug, Clone)]
struct ParentGpuGrant {
    pinned_bytes: u64,
    suspended_token: Option<String>,
}

#[derive(Default)]
struct GpuGrantLedger {
    /// Active & suspended GPU grants keyed by parent `RunKey`.
    grants: HashMap<RunKey, ParentGpuGrant>,
    /// Monotonic token sequence for `GpuRelease` / `GpuReacquire` handshakes.
    next_token_seq: u64,
    /// Number of simultaneously held active GPU grants (drops when a parent suspends so a child can
    /// be admitted on that GPU; blocks reacquire while another active grant occupies the single-GPU
    /// lane when `lane_capacity > 0`).
    active_grants: u64,
    suspended_grants: u64,
    active_pinned_bytes: u64,
    suspended_pinned_bytes: u64,
    release_count: u64,
    reacquire_count: u64,
    refused_count: u64,
    /// Optional single-GPU lane capacity enforced during A->B->A suspension/reacquisition tests.
    lane_capacity: Option<u64>,
}

impl GpuGrantLedger {
    fn snapshot(&self) -> GpuGrantCounters {
        GpuGrantCounters {
            active_grants: self.active_grants,
            suspended_grants: self.suspended_grants,
            active_pinned_bytes: self.active_pinned_bytes,
            suspended_pinned_bytes: self.suspended_pinned_bytes,
            release_count: self.release_count,
            reacquire_count: self.reacquire_count,
            refused_count: self.refused_count,
        }
    }

    fn register(&mut self, key: RunKey, pinned_bytes: u64) {
        if let Some(prev) = self.grants.remove(&key) {
            if prev.suspended_token.is_some() {
                self.suspended_grants = self.suspended_grants.saturating_sub(1);
                self.suspended_pinned_bytes =
                    self.suspended_pinned_bytes.saturating_sub(prev.pinned_bytes);
            } else {
                self.active_grants = self.active_grants.saturating_sub(1);
                self.active_pinned_bytes =
                    self.active_pinned_bytes.saturating_sub(prev.pinned_bytes);
            }
        }
        self.grants.insert(
            key,
            ParentGpuGrant {
                pinned_bytes,
                suspended_token: None,
            },
        );
        self.active_grants = self.active_grants.saturating_add(1);
        self.active_pinned_bytes = self.active_pinned_bytes.saturating_add(pinned_bytes);
    }

    fn unregister(&mut self, key: &RunKey) {
        if let Some(prev) = self.grants.remove(key) {
            if prev.suspended_token.is_some() {
                self.suspended_grants = self.suspended_grants.saturating_sub(1);
                self.suspended_pinned_bytes =
                    self.suspended_pinned_bytes.saturating_sub(prev.pinned_bytes);
            } else {
                self.active_grants = self.active_grants.saturating_sub(1);
                self.active_pinned_bytes =
                    self.active_pinned_bytes.saturating_sub(prev.pinned_bytes);
            }
        }
    }

    fn release_for_wait(
        &mut self,
        key: &RunKey,
        parent_id: &str,
        fallback_pinned_bytes: u64,
    ) -> Result<String, String> {
        if !self.grants.contains_key(key) {
            self.register(key.clone(), fallback_pinned_bytes);
        }
        let Some(entry) = self.grants.get_mut(key) else {
            self.refused_count = self.refused_count.saturating_add(1);
            return Err("parent has no releasable GPU grant".into());
        };
        if entry.suspended_token.is_some() {
            self.refused_count = self.refused_count.saturating_add(1);
            return Err("parent GPU grant is already suspended".into());
        }
        self.next_token_seq = self.next_token_seq.saturating_add(1);
        let token = format!("gpu-grant:{parent_id}:{}", self.next_token_seq);
        entry.suspended_token = Some(token.clone());
        let pinned = entry.pinned_bytes;
        self.active_grants = self.active_grants.saturating_sub(1);
        self.active_pinned_bytes = self.active_pinned_bytes.saturating_sub(pinned);
        self.suspended_grants = self.suspended_grants.saturating_add(1);
        self.suspended_pinned_bytes = self.suspended_pinned_bytes.saturating_add(pinned);
        self.release_count = self.release_count.saturating_add(1);
        Ok(token)
    }

    fn rollback_release(&mut self, key: &RunKey, grant_token: &str) {
        if let Some(entry) = self.grants.get_mut(key) {
            if entry.suspended_token.as_deref() == Some(grant_token) {
                entry.suspended_token = None;
                let pinned = entry.pinned_bytes;
                self.suspended_grants = self.suspended_grants.saturating_sub(1);
                self.suspended_pinned_bytes = self.suspended_pinned_bytes.saturating_sub(pinned);
                self.active_grants = self.active_grants.saturating_add(1);
                self.active_pinned_bytes = self.active_pinned_bytes.saturating_add(pinned);
                self.release_count = self.release_count.saturating_sub(1);
                self.refused_count = self.refused_count.saturating_add(1);
            }
        }
    }

    fn validate_suspended_token(&mut self, key: &RunKey, grant_token: &str) -> Result<(), String> {
        let Some(entry) = self.grants.get(key) else {
            self.refused_count = self.refused_count.saturating_add(1);
            return Err("no grant registered for parent".into());
        };
        let Some(expected) = entry.suspended_token.as_deref() else {
            self.refused_count = self.refused_count.saturating_add(1);
            return Err("parent GPU grant is not currently suspended".into());
        };
        if expected != grant_token {
            self.refused_count = self.refused_count.saturating_add(1);
            return Err(format!("grant_token mismatch: unexpected {grant_token:?}"));
        }
        Ok(())
    }

    fn record_reacquire_refused(&mut self, key: &RunKey, grant_token: &str) {
        if let Some(entry) = self.grants.get_mut(key) {
            if entry.suspended_token.as_deref() == Some(grant_token) {
                let pinned = entry.pinned_bytes;
                entry.suspended_token = None;
                self.suspended_grants = self.suspended_grants.saturating_sub(1);
                self.suspended_pinned_bytes = self.suspended_pinned_bytes.saturating_sub(pinned);
                self.grants.remove(key);
            }
        }
        self.refused_count = self.refused_count.saturating_add(1);
    }

    fn try_reacquire(&mut self, key: &RunKey, grant_token: &str) -> Result<Option<String>, String> {
        let Some(entry) = self.grants.get(key) else {
            self.refused_count = self.refused_count.saturating_add(1);
            return Err("no grant registered for parent".into());
        };
        let Some(expected) = entry.suspended_token.as_deref() else {
            self.refused_count = self.refused_count.saturating_add(1);
            return Err("parent GPU grant is not currently suspended".into());
        };
        if expected != grant_token {
            self.refused_count = self.refused_count.saturating_add(1);
            return Err(format!("grant_token mismatch: unexpected {grant_token:?}"));
        }
        if let Some(cap) = self.lane_capacity {
            if self.active_grants >= cap {
                return Ok(None);
            }
        }
        let entry = self.grants.get_mut(key).expect("checked above");
        let token = entry.suspended_token.take().expect("checked above");
        let pinned = entry.pinned_bytes;
        self.suspended_grants = self.suspended_grants.saturating_sub(1);
        self.suspended_pinned_bytes = self.suspended_pinned_bytes.saturating_sub(pinned);
        self.active_grants = self.active_grants.saturating_add(1);
        self.active_pinned_bytes = self.active_pinned_bytes.saturating_add(pinned);
        self.reacquire_count = self.reacquire_count.saturating_add(1);
        Ok(Some(token))
    }
}

pub(crate) struct Calls {
    service: Weak<Service>,
    /// Children prepare as runs do, with their parent's context.
    runs: Weak<Runs>,
    /// Running attempts that may call, by scope-qualified run key.
    parents: Mutex<HashMap<RunKey, Arc<Parent>>>,
    machine: Arc<crate::origin::Machine>,
    /// Each live call's fetches, by scope-qualified run key: its cancel ends them at once.
    fetches: Mutex<HashMap<RunKey, Vec<Weak<crate::access::Fetch>>>>,
    /// Active & suspended GPU grant ledger for parent child-wait suspension (`cr-444` Spec #5).
    gpu_grants: Mutex<GpuGrantLedger>,
    gpu_grants_cv: Condvar,
    stopped: Arc<AtomicBool>,
    nudge_thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

/// A running attempt that calls: its signer, spool, callables and calls.
struct Parent {
    key: RunKey,
    id: String,
    request: String,
    actor: String,
    spool: PathBuf,
    /// `(module, export)` of each invocable it may call across own package, built-ins,
    /// actor-installed packages (`.wasm` or native), and declared manifest calls.
    callables: Callables,
    /// It is itself memoized: a call it makes that is not means a replay of its result would skip
    /// that call's effects, so its result is not kept (`Engine::unmemoize`).
    pure: bool,
    /// The callables declared `memoize=True` (with or without an operation identity).
    pure_callables: std::collections::HashSet<(String, String)>,
    /// The parent's own file inputs: a child may be handed any of them.
    inputs: Vec<InputFile>,
    calls: Mutex<CallTable>,
}

impl Parent {
    /// What the child call `request` measured of where it is now: the bytes done of the download
    /// it is in, of their total, and its stage's steady step time.
    fn child_measured(&self, engine: &Engine, request: &str) -> Option<Value> {
        let child = self.calls.lock().unwrap().by_index.values().find(|c| c.request == request)?.child.clone();
        let progress: Value = serde_json::from_str(&engine.get(&child).ok()?.progress?).ok()?;
        let total = progress["bytes_total"].as_u64().filter(|total| *total > 0);
        let mut measured = json!({});
        if let Some(total) = total {
            (measured["bytes_done"], measured["bytes_total"]) = (progress["bytes_done"].as_u64()?.min(total).into(), total.into());
        }
        if let Some(steady) = progress.get("step_steady_ms") {
            measured["step_steady_ms"] = steady.clone();
        }
        Some(measured)
    }

    fn callable(&self, module: &str, export: &str) -> Result<&Callee, (&'static str, String)> {
        self.callables
            .get(&(module.to_owned(), export.to_owned()))
            .ok_or((
                "child_undeclared",
                format!("{module}.{export} is not an invocable of this package or its environment's"),
            ))?
            .as_ref()
            .ok_or((
                "child_ambiguous",
                format!("{module}.{export} is registered by more than one App in this environment"),
            ))
    }

    /// A call of this attempt has not ended: its executor is watched, and the parent waits on it.
    fn unfinished(&self, engine: &Engine) -> bool {
        let calls = self.calls.lock().unwrap();
        calls.by_index.values().any(|call| {
            engine
                .get(&call.child)
                .is_ok_and(|record| !record.state.terminal())
        })
    }
}

/// An attempt that may call: its calls' record, kept for the nudges while it lives.
pub(crate) struct Caller {
    calls: Arc<Calls>,
    parent: Arc<Parent>,
}
impl Caller {
    /// One of its attempt's call frames: a child call, poll, cancel, prefetch, or GPU release/reacquire.
    pub(crate) fn seam(&self, frame: &Frame) -> io::Result<(Answer, Option<File>)> {
        self.calls.seam(&self.parent, frame)
    }
}
impl Drop for Caller {
    fn drop(&mut self) {
        self.calls.parents.lock().unwrap().remove(&self.parent.key);
        let mut ledger = self.calls.gpu_grants.lock().unwrap_or_else(|e| e.into_inner());
        ledger.unregister(&self.parent.key);
        self.calls.gpu_grants_cv.notify_all();
    }
}

/// What a package's executor may call, sent on its Start (scoped to `active_entrypoint` and actor-installed packages).
pub(crate) fn call_interfaces_for(
    held: &HeldGeneration,
    active_entrypoint: Option<&str>,
    installed: &[crate::journal::Installation],
) -> Vec<CallInterface> {
    invocables(
        &held.record,
        &held.record.application,
        &held.record.interface,
        active_entrypoint,
        installed,
    )
    .0
}

/// What a package's executor may call, sent on its Start (own + built-ins, no actor-specific installs).
pub(crate) fn call_interfaces(held: &HeldGeneration) -> Vec<CallInterface> {
    call_interfaces_for(held, None, &[])
}

#[derive(Default)]
struct CallTable {
    /// The parent's nudge socket (`child_events`): a byte when one of its calls may have moved.
    watcher: Option<platform::ipc::LocalStream>,
    by_index: HashMap<u64, ChildCall>,
    /// Files the parent holds beyond its inputs, by digest, which its children may be handed:
    /// what earlier children returned, and what it saved and proved (`products::saved`).
    received: HashMap<String, Received>,
}

struct ChildCall {
    child: String,
    /// The callee and the author's label for it, for the parent's `call` event.
    module: String,
    function: String,
    label: String,
    /// Its `call` event is in the parent's log.
    recorded: bool,
    request: String,
    /// The answered result and grants, once the child succeeded (materialized once).
    settled: Option<(String, Vec<ByteGrant>)>,
    progress: (u64, Option<String>),
}

#[derive(Clone)]
struct Received {
    length: u64,
    media_type: String,
}

/// Evaluate a `Request::GpuRelease` frame against the parent's `degree`, pool suspension support,
/// and grant ledger (`review-5400-delta` A1).
fn handle_gpu_release_with_ledger(
    gpu_grants: &Mutex<GpuGrantLedger>,
    gpu_grants_cv: &Condvar,
    seq: u64,
    degree: u32,
    pool_supports_suspension: bool,
    parent_key: &RunKey,
    parent_id: &str,
    fallback_pinned: u64,
) -> Result<Answer, (&'static str, String)> {
    if degree == 0 {
        let mut answer = Answer::ok(seq);
        answer.state = "no_grant_held".into();
        return Ok(answer);
    }
    if !pool_supports_suspension {
        let mut ledger = gpu_grants.lock().unwrap_or_else(|e| e.into_inner());
        ledger.refused_count = ledger.refused_count.saturating_add(1);
        return Err((
            "gpu_release_refused",
            GPU_PARENT_SUSPENSION_UNSUPPORTED.into(),
        ));
    }
    if degree > 1 {
        let mut ledger = gpu_grants.lock().unwrap_or_else(|e| e.into_inner());
        ledger.refused_count = ledger.refused_count.saturating_add(1);
        return Err((
            "gpu_release_refused",
            format!(
                "multi-GPU gang parent (degree={degree}) cannot release a single rank during child wait"
            ),
        ));
    }
    let release_res = {
        let mut ledger = gpu_grants.lock().unwrap_or_else(|e| e.into_inner());
        let res = ledger.release_for_wait(parent_key, parent_id, fallback_pinned);
        gpu_grants_cv.notify_all();
        res
    };
    match release_res {
        Ok(grant_token) => {
            let mut answer = Answer::ok(seq);
            answer.state = "released".into();
            answer.result = grant_token;
            Ok(answer)
        }
        Err(reason) => Err(("gpu_release_refused", reason)),
    }
}

/// Strict pre-admission wire compatibility check for `child_call` (`cl-1497`, `Codex #5423`).
///
/// Enforced uniformly for BOTH native Strassen `#[entrypoint]` callers AND `.wasm` callers:
/// every child call MUST supply a nonempty `schema_hash` matching the callee's canonical
/// `schema_hash`; missing, mismatched, or unhashed callees are refused with `"schema_mismatch"`
/// before admission.
fn verify_child_schema_hash(
    module: &str,
    export: &str,
    call_schema_hash: &str,
    expected_schema_hash: Option<&str>,
) -> Result<(), (&'static str, String)> {
    let call_hash = call_schema_hash.trim();
    if call_hash.is_empty() {
        return Err((
            "schema_mismatch",
            format!("{module}.{export}: child call is missing required schema_hash"),
        ));
    }
    let Some(expected) = expected_schema_hash.filter(|s| !s.is_empty()) else {
        return Err((
            "schema_mismatch",
            format!(
                "{module}.{export}: callee declares no schema_hash for child call {call_hash}"
            ),
        ));
    };
    if !call_hash.eq_ignore_ascii_case(expected) {
        return Err((
            "schema_mismatch",
            format!(
                "{module}.{export}: caller schema_hash {call_hash} does not match callee schema_hash {expected}"
            ),
        ));
    }
    Ok(())
}

impl Calls {
    /// The machine's call broker; `runs` prepares children (none: no children).
    pub(crate) fn configure(
        service: &Arc<Service>,
        machine: Arc<crate::origin::Machine>,
        runs: Option<&Arc<Runs>>,
    ) -> io::Result<Arc<Self>> {
        let stopped = Arc::new(AtomicBool::new(false));
        let calls = Arc::new(Self {
            service: Arc::downgrade(service),
            runs: runs.map_or_else(Weak::new, Arc::downgrade),
            parents: Mutex::new(HashMap::new()),
            machine,
            fetches: Mutex::default(),
            gpu_grants: Mutex::new(GpuGrantLedger::default()),
            gpu_grants_cv: Condvar::new(),
            stopped: Arc::clone(&stopped),
            nudge_thread: Mutex::new(None),
        });
        let (watching, engine) = (Arc::downgrade(&calls), service.engine.clone());
        let handle = std::thread::Builder::new()
            .name("call-nudges".into())
            .spawn(move || nudge(watching, engine, stopped))?;
        *calls.nudge_thread.lock().unwrap() = Some(handle);
        service.configure_calls(calls.clone());
        Ok(calls)
    }

    /// Stops and joins the background `call-nudges` thread so its strong `Arc<Engine>` (and
    /// transitively `Arc<Store>` / `OwnerLock`) is dropped before shutdown returns.
    pub(crate) fn stop(&self, engine: &Engine) {
        self.stopped.store(true, Ordering::Release);
        self.gpu_grants_cv.notify_all();
        engine.notify_observed();
        if let Some(handle) = self.nudge_thread.lock().unwrap().take() {
            if handle.thread().id() != std::thread::current().id() {
                let _ = handle.join();
            }
        }
    }

    /// Snapshot live GPU grant and pinned-byte counters across parents (`cr-444` Spec #5).
    #[allow(dead_code)]
    pub(crate) fn gpu_grant_counters(&self) -> GpuGrantCounters {
        self.gpu_grants
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .snapshot()
    }

    /// Register (or update) an admitted parent's GPU grant and pinned byte footprint.
    #[allow(dead_code)]
    pub(crate) fn register_parent_gpu_grant(&self, key: RunKey, pinned_bytes: u64) {
        let mut ledger = self.gpu_grants.lock().unwrap_or_else(|e| e.into_inner());
        ledger.register(key, pinned_bytes);
        self.gpu_grants_cv.notify_all();
    }

    fn run_key(&self, id: &str) -> RunKey {
        match self.service.upgrade() {
            Some(service) => service.engine.run_key(id),
            None => RunKey::new(crate::sealed_vault::current_scope(), id),
        }
    }

    /// `key`'s attempt waits on a call it made.
    pub(crate) fn waiting(&self, engine: &Engine, key: &RunKey) -> bool {
        let parent = self.parents.lock().unwrap().get(key).cloned();
        parent.is_some_and(|parent| {
            crate::sealed_vault::within_scope_opt(key.scope.as_deref(), || {
                parent.unfinished(engine)
            })
        })
    }

    pub(crate) fn source_ready(&self, key: &RunKey) -> crate::access::Ready {
        self.runs
            .upgrade()
            .map_or(crate::access::Ready::Yes, |runs| runs.source_ready(key))
    }

    pub(crate) fn tensorfs(&self, id: &str) -> Option<api::machine::TensorFSOptions> {
        self.runs.upgrade().and_then(|runs| runs.tensorfs(id))
    }

    /// [`crate::runs::Runs::publish`].
    pub(crate) fn publish(&self, id: &str, tree: &str, lane: &str) -> Result<Option<(String, tensorfs::format::ObjectRef)>, crate::objects::Refused> {
        self.runs.upgrade().map_or(Ok(None), |runs| runs.publish(id, tree, lane))
    }

    /// One call's fetches, under its run's Hub access and ordered by its root's acceptance;
    /// they end with the call, or at once with its run's cancel.
    pub(crate) fn fetch(&self, record: &Execution) -> Arc<crate::access::Fetch> {
        let key = self.run_key(&record.id);
        let runs = self.runs.upgrade();
        let hub = runs.as_ref().and_then(|runs| runs.hub(&record.id));
        let fetch = crate::access::Fetch::new(self.machine.clone(), hub, record.root_seq());
        fetch.replaces(runs.and_then(|runs| runs.ahead(&record.id)));
        let mut fetches = self.fetches.lock().unwrap();
        let live = fetches.entry(key).or_default();
        live.retain(|fetch| fetch.strong_count() > 0);
        live.push(Arc::downgrade(&fetch));
        fetch
    }

    /// `record`'s attempt as a caller of its environment's callables (`document`: its App's
    /// interface).
    pub(crate) fn caller(
        self: &Arc<Self>,
        record: &Execution,
        held: &HeldGeneration,
        document: &Value,
        spool: &Path,
    ) -> Caller {
        let key = self.run_key(&record.id);
        let submission = record.submission.as_ref();
        let actor = submission.map(|s| s.actor.clone()).unwrap_or_default();
        let installed = self
            .service
            .upgrade()
            .and_then(|s| s.engine.installations(&actor).ok())
            .unwrap_or_default();
        let callables = invocables(
            &held.record,
            &record.invocation.module,
            document,
            Some(record.invocation.entrypoint.as_str()),
            &installed,
        )
        .1;
        let parent = Arc::new(Parent {
            key: key.clone(),
            id: record.id.clone(),
            request: submission.map_or_else(|| record.id.clone(), |s| s.request_id.clone()),
            actor,
            spool: spool.into(),
            callables,
            pure: api::interface::entrypoint(document, &record.invocation.entrypoint)
                .is_some_and(api::interface::memoized),
            pure_callables: pure_callables(&held.record, &installed),
            inputs: record.invocation.inputs.clone(),
            calls: Mutex::new(CallTable::default()),
        });
        self.parents.lock().unwrap().insert(key.clone(), parent.clone());
        if record.invocation.degree > 0 {
            let pinned_bytes = self
                .service
                .upgrade()
                .and_then(|s| s.pool().map(|p| p.scheduler().shared_pool().pinned_bytes()))
                .unwrap_or(0);
            self.register_parent_gpu_grant(key, pinned_bytes);
        }
        Caller { calls: self.clone(), parent }
    }

    /// What the store must not evict now (`objects::Objects::sweep`).
    pub(crate) fn sweep_objects(&self) -> io::Result<()> {
        match self.runs.upgrade() {
            Some(runs) => runs.objects.sweep(),
            None => Ok(()),
        }
    }

    /// A disk still low after every cache (`objects::Objects::make_room`).
    pub(crate) fn make_room(&self) -> io::Result<(usize, u64)> {
        match self.runs.upgrade() {
            Some(runs) => runs.objects.make_room(),
            None => Ok((0, 0)),
        }
    }

    /// Every unfinished child of `parent` is canceled with it.
    pub(crate) fn stop_children(&self, parent: &str) {
        let Some(service) = self.service.upgrade() else {
            return;
        };
        let Ok(children) = service.engine.children(parent) else {
            return;
        };
        for child in &children {
            cancel(&service.engine, child);
        }
    }

    /// A run's attempt has stopped: its children follow and prepare no more. A run that is
    /// queued again (deferred before it started) runs again and nothing ends.
    pub(crate) fn ended(&self, id: &str) {
        let Some(service) = self.service.upgrade() else {
            return;
        };
        if service.engine.get(id).is_ok_and(|r| r.state == State::Queued) {
            return;
        }
        let key = service.engine.run_key(id);
        self.fetches.lock().unwrap().remove(&key);
        self.stop_children(id);
        if let Some(runs) = self.runs.upgrade() {
            runs.end(&key);
        }
        let mut ledger = self.gpu_grants.lock().unwrap_or_else(|e| e.into_inner());
        ledger.unregister(&key);
        self.gpu_grants_cv.notify_all();
    }

    fn cancel_child(&self, parent: &Parent, call_index: u64) {
        let child = parent.calls.lock().unwrap().by_index.get(&call_index).map(|c| c.child.clone());
        if let (Some(child), Some(service)) = (child, self.service.upgrade()) {
            if let Ok(record) = service.engine.get(&child) {
                cancel(&service.engine, &record);
            }
        }
    }

    /// A cancel reached a run: its fetches end at once, and when no attempt runs (it was
    /// queued) its children end too.
    pub(crate) fn canceled(&self, record: &Execution) {
        if record.cancel_actor.is_none() {
            return;
        }
        let key = self.run_key(&record.id);
        for fetch in self.fetches.lock().unwrap().remove(&key).into_iter().flatten() {
            if let Some(fetch) = fetch.upgrade() {
                fetch.end();
            }
        }
        if record.state.terminal() {
            self.ended(&record.id);
        }
    }

    /// `child_call`: the call's run, accepted once per index (its intent must not change).
    fn child_call(&self, parent: &Parent, seq: u64, call: &executor_api::ChildCall) -> Result<Answer, (&'static str, String)> {
        let service = self
            .service
            .upgrade()
            .ok_or(("child_call_refused", "machine is stopping".into()))?;
        let callee = parent.callable(&call.module, &call.export)?;
        let mut target = callee.target();
        if callee.uninstalled_declared_release && callee.schema_hash.is_none() {
            // Uninstalled, unpinned declared release: never rubber-stamp a fabricated empty stub
            // hash. If the caller supplied a schema_hash, carry it into `Runs::prepare` to verify
            // strictly against the fetched release; otherwise `Runs::prepare` validates against
            // the fetched release's real manifest (`P1-2`).
            let supplied = call.schema_hash.trim();
            if !supplied.is_empty() {
                target.expected_schema_hash = Some(supplied.to_owned());
            }
        } else {
            verify_child_schema_hash(
                &call.module,
                &call.export,
                &call.schema_hash,
                callee.schema_hash.as_deref(),
            )?;
            if callee.uninstalled_declared_release {
                target.expected_schema_hash = callee.schema_hash.clone();
            }
        }
        let entrypoint = callee.entrypoint.as_str();
        let files = callee.files.as_deref();
        let callable = (call.module.clone(), call.export.clone());
        if parent.pure && !parent.pure_callables.contains(&callable) {
            let why = format!("it called {}.{}, which isn't memoized", call.module, call.export);
            let news = service.engine.unmemoize(&parent.id, &why).map_err(|e| ("child_call_refused", e.to_string()))?;
            if news {
                let warning = format!("This function's result won't be reused by later runs: {why}.");
                if let Err(error) = service.engine.append_warning(&parent.id, &warning) {
                    crate::private_io::warning(&service.engine, &parent.id, format_args!("{warning} ({error})"));
                }
            }
        }
        let runs = self
            .runs
            .upgrade()
            .ok_or(("child_call_refused", "machine is stopping".into()))?;
        // A file the parent saved is its to give, once its bytes prove it (`products::saved`).
        for file in &call.saved {
            if parent.calls.lock().unwrap().received.contains_key(&file.digest) {
                continue;
            }
            let (path, object) = crate::products::saved(&parent.spool, file)
                .map_err(|e| ("child.asset_ungranted", e.to_string()))?;
            runs.objects
                .adopt(&parent.actor, &parent.id, &path, &object)
                .map_err(|e| ("child_call_refused", e.to_string()))?;
            parent.calls.lock().unwrap().received.insert(
                file.digest.clone(),
                Received { length: object.length, media_type: file.media_type.clone() },
            );
        }
        let mut input: Value = crate::boundary_json::parse(call.payload.as_bytes()).map_err(|e| {
            (
                "child_call_refused",
                format!("call request is not JSON: {e}"),
            )
        })?;
        with_files(&mut input, files, &call.module, &call.export)?;
        // Every call is a serving call: its request, and the models it passes by value to the
        // callee's slots (null leaves a slot to the choice its parent carries for it).
        let (request_input, choices) = serving_call(&input, entrypoint)?;
        let mut calls = parent.calls.lock().unwrap();
        let inputs = child_inputs(&request_input, parent, &calls.received);
        let request = format!("{}/{}", parent.request, call.call_index);
        let intent = child_intent(&call.module, &call.export, &input);
        let caller = service
            .engine
            .get(&parent.id)
            .map_err(|e| ("child_call_refused", e.to_string()))?;
        let record = runs
            .child(&caller, &request, &intent, &target, entrypoint, request_input, inputs, choices)
            .map_err(|refusal| match refusal.code {
                "run_id_conflict" => (
                    "child_call_refused",
                    "an existing call index changed its exact intent".to_string(),
                ),
                code => (code, refusal.message),
            })?;
        calls.by_index.entry(call.call_index).or_insert(ChildCall {
            child: record.id.clone(),
            module: call.module.clone(),
            function: call.export.clone(),
            label: call.progress_label.clone(),
            recorded: false,
            request: request.clone(),
            settled: None,
            progress: (0, None),
        });
        drop(calls);
        self.state(parent, seq, call.call_index)
    }

    /// `child_poll`: the call's state; a success carries its result and the parent's grants.
    fn state(&self, parent: &Parent, seq: u64, call_index: u64) -> Result<Answer, (&'static str, String)> {
        let service = self
            .service
            .upgrade()
            .ok_or(("child_call_refused", "machine is stopping".into()))?;
        let mut calls = parent.calls.lock().unwrap();
        let CallTable {
            by_index, received, ..
        } = &mut *calls;
        let call = by_index.get_mut(&call_index).ok_or((
            "child_call_refused",
            "parent call has not been activated".into(),
        ))?;
        let record = service
            .engine
            .get(&call.child)
            .map_err(|e| ("child_call_refused", e.to_string()))?;
        let mut answer = Answer::ok(seq);
        answer.child_request_id = call.request.clone();
        if record.progress != call.progress.1 && record.progress.is_some() {
            call.progress = (call.progress.0 + 1, record.progress.clone());
        }
        if let Some(detail) = &call.progress.1 {
            let mut payload = serde_json::from_str::<Value>(detail).unwrap_or_else(|_| json!({}));
            if let Some(fields) = payload.as_object_mut() {
                fields.insert("call_request".into(), call.request.clone().into());
                fields.insert("call_attempt".into(), record.attempt.into());
            }
            answer.progress = Some(CallProgress { sequence: call.progress.0, payload: executor_api::Json(payload) });
        }
        match record.state {
            State::Completed => {
                if call.settled.is_none() {
                    let result = record
                        .result
                        .as_ref()
                        .ok_or(("child_failed", "child result is absent".into()))?;
                    let directory = parent
                        .spool
                        .join("child-results")
                        .join(call_index.to_string());
                    let (text, rows, held) =
                        receive(&service.engine, &record.id, result, &parent.spool, &directory)
                            .map_err(|e| ("child_result_unavailable", e.to_string()))?;
                    let settled = (text, rows);
                    // Each file is the signer's object too: a later child may be handed it.
                    let runs = self
                        .runs
                        .upgrade()
                        .ok_or(("child_call_refused", "machine is stopping".into()))?;
                    for (local, object) in &held {
                        runs.objects
                            .adopt(&parent.actor, &parent.id, local, object)
                            .map_err(|e| ("child_result_unavailable", e.to_string()))?;
                    }
                    for row in &settled.1 {
                        received.insert(
                            row.digest.clone(),
                            Received { length: row.length, media_type: row.media_type.clone() },
                        );
                    }
                    call.settled = Some(settled);
                }
                let (result, grants) = call.settled.clone().expect("settled above");
                answer.state = "succeeded".into();
                answer.result = result;
                answer.byte_grants = grants;
            }
            State::Failed => {
                let failure = Failure::decode(record.failure.as_deref().unwrap_or_default())
                    .map_err(|error| ("failure_record_invalid", error.to_string()))?;
                answer.ok = false;
                answer.code = failure.code;
                answer.detail = failure.message;
                answer.traceback = child_traceback(&service.engine, &record.id);
            }
            State::Canceled => {
                answer.ok = false;
                answer.code = "child_canceled".into();
                answer.detail = "the child run was canceled".into();
            }
            _ => answer.state = "pending".into(),
        }
        if record.state.terminal() && !call.recorded {
            call.recorded = record_call(&service.engine, parent, call_index, call, &record);
        }
        Ok(answer)
    }

    fn seam(&self, parent: &Parent, frame: &Frame) -> io::Result<(Answer, Option<File>)> {
        let answered = match &frame.request {
            Some(Request::ChildCall(call)) => self.child_call(parent, frame.seq, call),
            Some(Request::ChildPoll(poll)) => self.state(parent, frame.seq, poll.call_index),
            Some(Request::ChildCancel(stop)) => {
                self.cancel_child(parent, stop.call_index);
                let mut answer = Answer::ok(frame.seq);
                answer.state = "pending".into();
                Ok(answer)
            }
            Some(Request::ChildForget(forget)) => {
                let mut calls = parent.calls.lock().unwrap();
                let settled = calls.by_index.get(&forget.call_index).and_then(|c| {
                    let record = self.service.upgrade()?.engine.get(&c.child).ok()?;
                    Some(record.state.terminal())
                });
                if settled == Some(true) {
                    calls.by_index.remove(&forget.call_index);
                }
                Ok(Answer::ok(frame.seq))
            }
            Some(Request::ChildEvents(_)) => {
                let (ours, theirs) = platform::ipc::pair()?;
                ours.set_nonblocking(true)?;
                parent.calls.lock().unwrap().watcher = Some(ours);
                return Ok((
                    Answer::ok(frame.seq),
                    Some(File::from(platform::handles::Owned::from(theirs))),
                ));
            }
            // A hint about a future call: Engine may prepare its weights and ask Runtime
            // to build the construction. This answer does not promise completed loading.
            // A hint: its failure fails nothing, and the Runtime ignores this code.
            Some(Request::ModelPrefetch(prefetch)) => self.model_prefetch(parent, frame.seq, prefetch).map_err(|(code, why)| {
                if let Some(service) = self.service.upgrade() {
                    crate::private_io::warning(&service.engine, &parent.id, format_args!("model prefetch was not taken ({code}): {why}"));
                }
                ("model_prefetch_unsupported", why)
            }),
            // A model the call reads now: what of it isn't here comes before everything else (cl-966), answered once it has.
            Some(Request::ModelNeed(need)) => self.model_need_inner(&parent.id, frame.seq, need),
            Some(Request::GpuRelease(_)) => {
                let service = self
                    .service
                    .upgrade()
                    .ok_or_else(|| io::Error::other("the machine is stopping"))?;
                let record = service.engine.get(&parent.id)?;
                let pool = service.pool();
                let pool_supports_suspension = pool
                    .as_ref()
                    .is_some_and(|p| p.supports_gpu_parent_suspension());
                let fallback_pinned = pool
                    .as_ref()
                    .map(|p| p.scheduler().shared_pool().pinned_bytes())
                    .unwrap_or(0);
                let mut res = handle_gpu_release_with_ledger(
                    &self.gpu_grants,
                    &self.gpu_grants_cv,
                    frame.seq,
                    record.invocation.degree,
                    pool_supports_suspension,
                    &parent.key,
                    &parent.id,
                    fallback_pinned,
                );
                if let Ok(ref ans) = res {
                    if ans.state == "released" {
                        if let Some(ref pool) = pool {
                            if let Err(reason) = pool.release(&parent.key, &ans.result) {
                                {
                                    let mut ledger = self
                                        .gpu_grants
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner());
                                    ledger.rollback_release(&parent.key, &ans.result);
                                    self.gpu_grants_cv.notify_all();
                                }
                                res = Err(("gpu_release_refused", reason));
                            }
                        }
                    }
                }
                res
            }
            Some(Request::GpuReacquire(reacq)) => {
                let service = self
                    .service
                    .upgrade()
                    .ok_or_else(|| io::Error::other("the machine is stopping"))?;
                if self.stopped.load(Ordering::Acquire) {
                    Err(("gpu_reacquire_refused", "machine is stopping".into()))
                } else if service
                    .engine
                    .get(&parent.id)
                    .is_ok_and(|r| r.cancel_actor.is_some())
                {
                    Err(("gpu_reacquire_refused", "parent run was canceled".into()))
                } else {
                    let token_check = {
                        let mut ledger = self.gpu_grants.lock().unwrap_or_else(|e| e.into_inner());
                        ledger.validate_suspended_token(&parent.key, &reacq.grant_token)
                    };
                    if let Err(reason) = token_check {
                        Err(("gpu_reacquire_refused", reason))
                    } else {
                        let pool_res = match service.pool() {
                            Some(pool) if pool.supports_gpu_parent_suspension() => {
                                pool.reacquire(&parent.key, &reacq.grant_token)
                            }
                            _ => Ok(()),
                        };
                        match pool_res {
                            Err(reason) => {
                                let mut ledger =
                                    self.gpu_grants.lock().unwrap_or_else(|e| e.into_inner());
                                ledger.record_reacquire_refused(&parent.key, &reacq.grant_token);
                                self.gpu_grants_cv.notify_all();
                                Err(("gpu_reacquire_refused", reason))
                            }
                            Ok(()) => {
                                let mut ledger =
                                    self.gpu_grants.lock().unwrap_or_else(|e| e.into_inner());
                                loop {
                                    if self.stopped.load(Ordering::Acquire) {
                                        break Err((
                                            "gpu_reacquire_refused",
                                            "machine is stopping".into(),
                                        ));
                                    }
                                    if service
                                        .engine
                                        .get(&parent.id)
                                        .is_ok_and(|r| r.cancel_actor.is_some())
                                    {
                                        break Err((
                                            "gpu_reacquire_refused",
                                            "parent run was canceled".into(),
                                        ));
                                    }
                                    match ledger.try_reacquire(&parent.key, &reacq.grant_token) {
                                        Ok(Some(token)) => {
                                            self.gpu_grants_cv.notify_all();
                                            let mut answer = Answer::ok(frame.seq);
                                            answer.state = "reacquired".into();
                                            answer.result = token;
                                            break Ok(answer);
                                        }
                                        Ok(None) => {
                                            ledger = self
                                                .gpu_grants_cv
                                                .wait(ledger)
                                                .unwrap_or_else(|e| e.into_inner());
                                        }
                                        Err(reason) => break Err(("gpu_reacquire_refused", reason)),
                                    }
                                }
                            }
                        }
                    }
                }
            }
            _ => return Ok((Answer::unavailable(frame.seq), None)),
        };
        Ok((
            answered.unwrap_or_else(|(code, detail)| crate::device_executor::refused(frame.seq, code, detail)),
            None,
        ))
    }

    /// Handle an executor's `Request::ModelNeed` for run `id` (during `Load`, `PrepareRequest`,
    /// or `Invoke`): downloads the requested component(s) or explicit object at
    /// `priority::EMERGENCY`, pins the checkpoint under the run's live fetch hold, and returns the
    /// wire `Answer`.
    pub(crate) fn model_need_for(&self, id: &str, seq: u64, need: &ModelNeed) -> Answer {
        self.model_need_inner(id, seq, need)
            .unwrap_or_else(|(code, detail)| crate::device_executor::refused(seq, code, detail))
    }

    fn model_need_inner(&self, id: &str, seq: u64, need: &ModelNeed) -> Result<Answer, (&'static str, String)> {
        let runs = self.runs.upgrade().ok_or(("model_need_unsupported", "the machine is stopping".into()))?;
        let (held, pin) = runs
            .need(id, need)
            .map_err(|error| (error.code, error.message))?;
        // Held by its call until it ends, so the executor that asked opens it here (tfs-302).
        let key = self.run_key(id);
        let live = self.fetches.lock().unwrap().get(&key).and_then(|live| live.iter().rev().find_map(Weak::upgrade));
        if let Some(fetch) = live {
            fetch.hold(vec![held]);
            fetch.hold_pins(vec![pin]);
        }
        Ok(Answer::ok(seq))
    }

    fn model_prefetch(&self, parent: &Parent, seq: u64, prefetch: &ModelPrefetch) -> Result<Answer, (&'static str, String)> {
        let callee = parent.callable(&prefetch.module, &prefetch.export)?;
        let target = callee.target();
        let entrypoint = callee.entrypoint.as_str();
        // Explicit choices use the ordinary child-call decoder and selection path; a hint
        // cannot turn a model name into byte authority.
        let raw = if prefetch.payload.is_empty() { "{}" } else { &prefetch.payload };
        let models = crate::boundary_json::parse(raw.as_bytes())
            .map_err(|error| ("child_call_refused", format!("prefetch choices are not JSON: {error}")))?;
        let choices = model_choices(&models, entrypoint)?;
        let runs = self.runs.upgrade().ok_or((
            "model_prefetch_unsupported", "machine does not prepare child models".into(),
        ))?;
        let service = self.service.upgrade().ok_or((
            "model_prefetch_unsupported", "machine is stopping".into(),
        ))?;
        let caller = service.engine.get(&parent.id)
            .map_err(|error| ("child_call_refused", error.to_string()))?;
        runs.prefetch(&caller, &target, entrypoint, choices)
            .map_err(|error| (error.code, error.message))?;
        Ok(Answer::ok(seq))
    }
}

/// A child follows its parent's stop: canceled.
fn cancel(engine: &Engine, child: &Execution) {
    let actor = child.submission.as_ref().map(|s| s.actor.as_str()).unwrap_or_default();
    if let Err(error) = engine.cancel(&child.id, actor) {
        crate::private_io::warning(engine, &child.id, format_args!("child of {} remains: {error}", child.invocation.parent));
    }
}

/// What an attempt's progress frames told so far: its completed units, its stage's last step
/// and the times of its last few after the first (which carries the stage's setup), and once it
/// runs, when it started and its whole time here (None: no estimate), the stage it is in and when
/// that began, and the overall share shown.
#[derive(Default)]
pub(crate) struct Seen {
    pub completed: u64,
    steps: (String, u64, Vec<f64>),
    timed: Option<Option<(u64, f64)>>,
    stage: (String, u64),
    overall: f64,
    /// Set once observed elapsed time or counted stage pace outgrows the historical whole-run
    /// estimate, invalidating any high-water mark derived from the stale prior (`cl-1452`).
    prior_unreliable: bool,
    /// Set once a counted stage reaches completion (`done >= 1.0`), distinguishing post-work
    /// epilogue stages (e.g. `decoding`) from pre-work stages (e.g. `encoding prompt`).
    counted_stage_done: bool,
}

/// The overall share short of the run's end: only its end is done.
const OVERALL_UNDER: f64 = 0.99;

impl Seen {
    /// Run `id`'s overall share (Paul 11-09, 2a): its time running over its whole time here
    /// (`estimate::whole_ms`, worked out once under the active VRAM limit regime), never falling
    /// while the prior holds; None without an applicable estimate. When elapsed time or live
    /// counted stage pace outgrows the prior (`cl-1452`), any stale near-complete high-water mark
    /// is discarded in favor of live remaining steps (or None until pace is measured, so Calcifer
    /// prefers counted stage progress over false 99%).
    fn overall(
        &mut self,
        engine: &Engine,
        pool: &crate::gpu_service::Pool,
        id: &str,
        frame: &Frame,
        steady_ms: Option<f64>,
    ) -> Option<f64> {
        if self.timed.is_none() {
            let record = engine.get(id).ok().filter(|record| record.started_at_ms > 0)?;
            // A retried attempt goes on from the share its run watched.
            let shown = record.progress.as_deref().and_then(|p| serde_json::from_str::<Value>(p).ok());
            self.overall = shown.and_then(|p| p["overall_fraction"].as_f64()).unwrap_or(0.0);
            let whole = crate::estimate::whole_ms(engine, &record, pool.memory_limit_bytes())
                .ok()
                .flatten()
                .filter(|ms| *ms > 0.0);
            self.timed = Some(whole.map(|whole| (record.started_at_ms, whole)));
        }
        let (started, whole) = self.timed.flatten()?;
        let now = (crate::machine::lifecycle::now_ms() as u64).max(started);
        self.overall_at(started, whole, now, frame, steady_ms)
    }

    fn overall_at(
        &mut self,
        started: u64,
        prior_whole: f64,
        now: u64,
        frame: &Frame,
        steady_ms: Option<f64>,
    ) -> Option<f64> {
        let now = now.max(started);
        if self.stage.0 != frame.stage {
            self.stage = (frame.stage.clone(), now);
        }
        let elapsed = (now - started) as f64;
        // A decode's tokens are no share of their cap; byte transfers are tracked separately.
        let counted_units = frame.unit != api::calcifer::TOKENS && frame.unit != BYTES;
        let step_counts = match (frame.position, frame.total) {
            (Some(position), Some(total)) if total > 0 && counted_units => Some((position, total)),
            _ => None,
        };
        let done = match step_counts {
            Some((position, total)) => Some((position as f64 / total as f64).clamp(0.0, 1.0)),
            None if counted_units => frame.stage_fraction.filter(|f| f.is_finite() && *f >= 0.0).map(|f| f.min(1.0)),
            None => None,
        };
        let stage_incomplete = step_counts.is_some_and(|(pos, total)| pos < total)
            || done.is_some_and(|d| d < 1.0);
        if stage_incomplete {
            self.counted_stage_done = false;
        } else if step_counts.is_some_and(|(pos, total)| pos >= total) || done.is_some_and(|d| d >= 1.0) {
            self.counted_stage_done = true;
        }
        // Projected total duration from live counted stage pace: prefer steady step pace, else
        // reported step_ms, else stage wall time once elapsed.
        let paced = if let Some((position, total)) = step_counts.filter(|(pos, total)| pos < total) {
            let pace_ms = steady_ms
                .filter(|ms| ms.is_finite() && *ms > 0.0)
                .or_else(|| (self.steps.0 == frame.stage).then(|| steady(&self.steps.2)).flatten())
                .or_else(|| frame.step_ms.filter(|ms| ms.is_finite() && *ms > 0.0))
                .or_else(|| (position > 0 && now > self.stage.1).then(|| (now - self.stage.1) as f64 / position as f64));
            pace_ms.map(|pace| elapsed + (total - position) as f64 * pace)
        } else {
            done.filter(|d| *d > 0.0 && *d < 1.0 && now > self.stage.1)
                .map(|d| (self.stage.1 - started) as f64 + (now - self.stage.1) as f64 / d)
        };
        let exceeded = paced.is_some_and(|p| p > prior_whole)
            || (elapsed >= prior_whole && (stage_incomplete || !self.counted_stage_done));
        if exceeded && !self.prior_unreliable {
            self.prior_unreliable = true;
            self.overall = 0.0;
        }
        if self.prior_unreliable {
            if stage_incomplete {
                let Some(projected) = paced.filter(|p| p.is_finite() && *p > 0.0) else {
                    return None;
                };
                let frac = (elapsed / projected).min(OVERALL_UNDER);
                if self.overall >= OVERALL_UNDER {
                    self.overall = 0.0;
                }
                self.overall = self.overall.max(frac);
                return Some(self.overall);
            }
            if !self.counted_stage_done {
                return None;
            }
        }
        let whole = paced.map_or(prior_whole, |paced| prior_whole.max(paced));
        let frac = (elapsed / whole).min(OVERALL_UNDER);
        if stage_incomplete && self.overall >= OVERALL_UNDER && frac < OVERALL_UNDER {
            self.overall = frac;
        } else {
            self.overall = self.overall.max(frac);
        }
        Some(self.overall)
    }
}

/// The unit of a count of bytes (`Frame::unit`).
const BYTES: &str = "bytes";

/// How many of a stage's latest steps its steady pace is the median of.
const STEADY_OF: usize = 5;

/// The median of a stage's latest steps after its first: its pace, which one slow step doesn't move.
fn steady(steps: &[f64]) -> Option<f64> {
    let mut sorted = steps.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    (n > 0).then(|| if n % 2 == 1 { sorted[n / 2] } else { (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0 })
}

/// A stage as the record keeps it: whole for any a call says (a child's under its caller's, a stack
/// of LoRAs), bounded for one that runs on.
const STAGE_CHARS: usize = 1000;

/// One progress frame of run `id`'s executor: a package log line, or its stage, with its steady
/// step time (the child call's it relays, when it is one, and that call's download bytes).
pub(crate) fn observe(engine: &Engine, pool: &crate::gpu_service::Pool, id: &str, seen: &mut Seen, frame: &Frame, caller: Option<&Caller>) {
    if !(frame.request_id.is_empty() || frame.request_id == id) {
        return;
    }
    if let Some((level, text)) = frame.log() {
        let _ = engine.append_package_log(id, level, &text);
        return;
    }
    if frame.stage.is_empty() {
        return;
    }
    // `advance` is the attempt's monotone position in completed units (Runtime
    // `Telemetry`); a zero one is telemetry, not work.
    seen.completed = seen.completed.max(frame.advance);
    let mut payload = json!({"stage": frame.stage.chars().take(STAGE_CHARS).collect::<String>(), "step_ms": frame.step_ms.unwrap_or(0.0)});
    // A count of bytes (the Runtime's `loading <component>`) is bytes: a rate and a time left, never steps (cl-921).
    let bytes = frame.unit == BYTES;
    for (name, value) in [
        ("stage_fraction", frame.stage_fraction.map(Value::from)),
        (if bytes { "bytes_done" } else { "position" }, frame.position.map(Value::from)),
        (if bytes { "bytes_total" } else { "total" }, frame.total.map(Value::from)),
    ] {
        if let Some(value) = value {
            payload[name] = value;
        }
    }
    if frame.unit == api::calcifer::TOKENS {
        payload["unit"] = api::calcifer::TOKENS.into();
    }
    if let Some(phase) = frame.phase.filter(|p| *p != executor_api::StagePhase::Unknown) {
        if let Ok(val) = serde_json::to_value(phase) {
            payload["phase"] = val;
        }
    }
    if let Some(preview) = engine.preview_number(id) {
        payload["preview"] = preview.into();
    }
    let mut steady_ms = None;
    let call = frame.call_request.as_deref().filter(|call| !call.is_empty());
    match (call, frame.position, frame.step_ms.filter(|ms| *ms > 0.0)) {
        (Some(call), ..) => {
            let measured = caller.and_then(|caller| caller.parent.child_measured(engine, call));
            for (name, value) in measured.as_ref().and_then(Value::as_object).into_iter().flatten() {
                payload[name] = value.clone();
            }
            steady_ms = payload
                .get("step_steady_ms")
                .and_then(Value::as_f64)
                .filter(|ms| ms.is_finite() && *ms > 0.0);
        }
        (None, Some(position), Some(ms)) => {
            // A step of its loop, or a token (not a load's bytes, which come timed too): past its loads, so a stage may read beside
            // it now (cl-1318: a load's frame let one restart during SDXL's construction, 44652269206).
            if frame.total.is_some() && (frame.unit.is_empty() || frame.unit == api::calcifer::TOKENS) {
                pool.stepped(engine, id, frame);
            }
            if seen.steps.0 != frame.stage {
                seen.steps = (frame.stage.clone(), 0, vec![]);
            }
            let (_, last, after_first) = &mut seen.steps;
            if position > 1 && position != *last {
                after_first.push(ms);
                if after_first.len() > STEADY_OF {
                    after_first.remove(0);
                }
            }
            *last = position;
            if let Some(s) = steady(after_first) {
                steady_ms = Some(s);
                payload["step_steady_ms"] = s.into();
            }
        }
        _ => {}
    }
    if let Some(overall) = seen.overall(engine, pool, id, frame, steady_ms) {
        payload["overall_fraction"] = overall.into();
    }
    let _ = engine.observe_progress(id, seen.completed, payload.to_string());
}

/// `(module, export)` (and `(package, export)` for canonical `cozy.package/1` operations) of every
/// invocable of the environment declared `memoize=True`.
fn pure_callables(
    generation: &crate::catalog::Generation,
    installed: &[crate::journal::Installation],
) -> std::collections::HashSet<(String, String)> {
    let mut set = std::collections::HashSet::new();
    let collect = |iface: &Value, fallback_pkg: Option<&str>, set: &mut std::collections::HashSet<(String, String)>| {
        let pkg = iface
            .get("package")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .or(fallback_pkg)
            .map(api::registry::normalize_package);
        for entry in api::interface::entrypoints(iface) {
            if !api::interface::memoized(entry) {
                continue;
            }
            let Some(name) = api::interface::name(entry) else {
                continue;
            };
            if let Some((module, export)) = api::interface::callable(entry) {
                set.insert((module.into(), export.into()));
                if let Some(ref p) = pkg {
                    if !p.is_empty() && p != module {
                        set.insert((p.clone(), export.into()));
                    }
                }
            } else if let Some(ref p) = pkg {
                if !p.is_empty() {
                    set.insert((p.clone(), name.into()));
                }
            }
        }
    };
    collect(&generation.interface, Some(&generation.package), &mut set);
    for inst in installed {
        if let Ok(iface) = serde_json::from_slice::<Value>(&inst.interface) {
            collect(&iface, Some(&inst.package), &mut set);
        }
    }
    set
}

#[derive(Clone, Debug)]
struct Callee {
    package: String,
    application: String,
    entrypoint: String,
    installation: Option<String>,
    release: Option<String>,
    digest: Option<String>,
    files: Option<String>,
    schema_hash: Option<String>,
    /// True when this callee comes solely from a parent's declared `calls[]` entry for a
    /// release not yet installed locally (so its real schema is verified after fetch in `Runs::prepare`).
    uninstalled_declared_release: bool,
}

impl Callee {
    fn target(&self) -> crate::runs::ChildTarget {
        crate::runs::ChildTarget {
            package: self.package.clone(),
            application: self.application.clone(),
            installation: self.installation.clone(),
            release: self.release.clone(),
            digest: self.digest.clone(),
            expected_schema_hash: if self.uninstalled_declared_release {
                self.schema_hash.clone()
            } else {
                None
            },
        }
    }
}

/// Every callable reachable by this attempt across its own package, built-ins, actor-installed
/// packages (`.wasm` or native), and the active entrypoint's declared manifest `calls` (`cl-1497`).
/// None names a `(module, export)` ambiguously owned by two distinct packages: only that call is refused.
type Callables = HashMap<(String, String), Option<Callee>>;

fn canonical_callable_package(raw: &str) -> String {
    let norm = api::registry::normalize_package(raw);
    api::builtins::find(&norm)
        .map(|b| b.package.to_owned())
        .unwrap_or(norm)
}

fn invocables(
    generation: &crate::catalog::Generation,
    application: &str,
    own: &Value,
    active_entrypoint: Option<&str>,
    installed: &[crate::journal::Installation],
) -> (Vec<CallInterface>, Callables) {
    let mut rows = vec![];
    let mut callables: Callables = HashMap::new();
    let own_pkg = canonical_callable_package(
        own.get("package")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or(&generation.package),
    );

    struct SourcePkg {
        package: String,
        aliases: Vec<String>,
        application: String,
        installation: Option<String>,
        release: Option<String>,
        interface: Value,
        is_own: bool,
        is_builtin: bool,
    }

    let mut sources: Vec<SourcePkg> = Vec::new();
    // 1. Own package (including internal entrypoints). Leave `release: None` so same-package
    //    self-helper calls never fail when local dev installations omit or vary `release` (`P2-2`).
    sources.push(SourcePkg {
        package: own_pkg.clone(),
        aliases: Vec::new(),
        application: application.to_owned(),
        installation: None,
        release: None,
        interface: own.clone(),
        is_own: true,
        is_builtin: api::builtins::find(&own_pkg).is_some(),
    });
    if generation.application != application && !generation.application.is_empty() {
        let gen_pkg = canonical_callable_package(
            generation
                .interface
                .get("package")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or(&generation.package),
        );
        let is_own = gen_pkg == own_pkg;
        sources.push(SourcePkg {
            package: gen_pkg.clone(),
            aliases: Vec::new(),
            application: generation.application.clone(),
            installation: None,
            release: if is_own || generation.version.is_empty() {
                None
            } else {
                Some(generation.version.clone())
            },
            interface: generation.interface.clone(),
            is_own,
            is_builtin: api::builtins::find(&gen_pkg).is_some(),
        });
    }

    // 2. Actor-installed packages (`.wasm` and native packages installed for the same actor).
    for inst in installed {
        let Ok(iface) = serde_json::from_slice::<Value>(&inst.interface) else {
            continue;
        };
        let pkg = canonical_callable_package(
            iface
                .get("package")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or(&inst.package),
        );
        if pkg.is_empty() || pkg == own_pkg {
            continue;
        }
        let app = api::interface::application(&iface)
            .unwrap_or("wasm:app")
            .to_owned();
        sources.push(SourcePkg {
            package: pkg.clone(),
            aliases: Vec::new(),
            application: app,
            installation: Some(inst.alias.clone()),
            release: (!inst.release.is_empty()).then(|| inst.release.clone()),
            interface: iface,
            is_own: false,
            is_builtin: api::builtins::find(&pkg).is_some(),
        });
    }

    // 3. Built-in Strassen and native LLM packages (public entrypoints).
    for b in api::builtins::all() {
        if b.package == own_pkg {
            continue;
        }
        sources.push(SourcePkg {
            package: b.package.to_owned(),
            aliases: b.aliases.iter().map(|a| (*a).to_owned()).collect(),
            application: b.application.to_owned(),
            installation: None,
            release: None,
            interface: b.interface_value(),
            is_own: false,
            is_builtin: true,
        });
    }

    let mut runtime_registry: Option<Option<Arc<api::registry::Registry>>> = None;

    let insert_key = |callables: &mut Callables, key: (String, String), callee: &Callee| -> bool {
        if let Some(existing) = callables.get_mut(&key) {
            if existing
                .as_ref()
                .is_some_and(|prev| prev.package != callee.package)
            {
                *existing = None;
            }
            false
        } else {
            callables.insert(key, Some(callee.clone()));
            true
        }
    };

    for src in &sources {
        let builtin_pkg = api::builtins::find(&src.package)
            .or_else(|| api::builtins::find_by_application(&src.application))
            .map(|b| b.package);
        for entry in api::interface::entrypoints(&src.interface) {
            let Some(name) = api::interface::name(entry) else {
                continue;
            };
            // Another package's internal callable is its own business.
            if !src.is_own && api::interface::internal(entry) {
                continue;
            }
            let (module, export) = match api::interface::callable(entry) {
                Some((m, e)) => (m, e),
                None if !src.package.is_empty() => (src.package.as_str(), name),
                None => continue,
            };
            let files = api::interface::files_parameter(entry).map(String::from);
            let schema_hash = entry
                .get("schema_hash")
                .and_then(Value::as_str)
                .and_then(api::registry::normalize_schema_hash)
                .or_else(|| {
                    let pkg = builtin_pkg?;
                    if let Some(h) = api::builtins::schema_hash(pkg, name) {
                        return Some(h);
                    }
                    let registry = runtime_registry
                        .get_or_insert_with(|| {
                            crate::registry::Builtins::shared()
                                .for_executor(generation.native_executor.as_ref())
                                .ok()
                        })
                        .as_deref()?;
                    registry.schema_hash(pkg, name).map(str::to_owned)
                })
                .or_else(|| api::interface::function_schema_hash(&src.package, entry));

            let callee = Callee {
                package: src.package.clone(),
                application: src.application.clone(),
                entrypoint: name.to_owned(),
                installation: src.installation.clone(),
                release: src.release.clone(),
                digest: None,
                files,
                schema_hash: schema_hash.clone(),
                uninstalled_declared_release: false,
            };

            let primary_inserted =
                insert_key(&mut callables, (module.to_owned(), export.to_owned()), &callee);
            if !src.package.is_empty() && src.package != module {
                insert_key(
                    &mut callables,
                    (src.package.clone(), export.to_owned()),
                    &callee,
                );
            }
            for alias in &src.aliases {
                let norm_alias = api::registry::normalize_package(alias);
                if !norm_alias.is_empty() && norm_alias != src.package && norm_alias != module {
                    insert_key(&mut callables, (norm_alias, export.to_owned()), &callee);
                }
            }
            if primary_inserted {
                rows.push(CallInterface {
                    module: module.into(),
                    export: export.into(),
                    package: src.package.clone(),
                    schema_hash: schema_hash.unwrap_or_default(),
                    self_call: src.is_own,
                    builtin: (src.is_builtin && !src.is_own).then(|| "operations".into()),
                });
            }
        }
    }

    // 4. Declared manifest `calls` scoped strictly to `active_entrypoint` (`P1-2`): enrich pinned
    //    release/digest on existing entries and register any not-yet-installed declared release
    //    targets WITHOUT fabricating empty-stub schema hashes.
    let active_entry = active_entrypoint
        .map(str::trim)
        .filter(|ep| !ep.is_empty())
        .and_then(|ep| api::interface::entrypoint(own, ep));
    if let Some(entry) = active_entry {
        if let Some(declared_calls) = entry.get("calls").and_then(Value::as_array) {
            for call in declared_calls {
                let (Some(raw_pkg), Some(func)) = (
                    call.get("package").and_then(Value::as_str),
                    call.get("function").and_then(Value::as_str),
                ) else {
                    continue;
                };
                let pkg = canonical_callable_package(raw_pkg);
                if pkg.is_empty() || func.is_empty() {
                    continue;
                }
                let release = call
                    .get("release")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                    .map(str::to_owned);
                let digest = call
                    .get("digest")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                    .map(str::to_owned);
                let key = (pkg.clone(), func.to_owned());
                if let Some(Some(existing)) = callables.get_mut(&key) {
                    if let Some(rel) = release {
                        existing.release = Some(rel);
                    }
                    if let Some(dig) = digest {
                        existing.digest = Some(dig);
                    }
                    continue;
                }
                let pinned_schema_hash = call
                    .get("schema_hash")
                    .and_then(Value::as_str)
                    .and_then(api::registry::normalize_schema_hash);
                let callee = Callee {
                    package: pkg.clone(),
                    application: String::new(),
                    entrypoint: func.to_owned(),
                    installation: None,
                    release,
                    digest,
                    files: None,
                    schema_hash: pinned_schema_hash.clone(),
                    uninstalled_declared_release: true,
                };
                if insert_key(&mut callables, key, &callee) {
                    rows.push(CallInterface {
                        module: pkg.clone(),
                        export: func.to_owned(),
                        package: pkg,
                        schema_hash: pinned_schema_hash.unwrap_or_default(),
                        self_call: false,
                        builtin: None,
                    });
                }
            }
        }
    }

    (rows, callables)
}

/// A call's files, placed at the callee's Files parameter: the callee, its inputs' custody and its memo identity read one
/// ordinary request. Runtime 0.47 passes them by `assets=` (a list beside the request); 0.46 sends them inside the request,
/// as that parameter. Either is taken; both at once is refused. Absent, the parameter is an empty list.
fn with_files(call: &mut Value, parameter: Option<&str>, module: &str, export: &str) -> Result<(), (&'static str, String)> {
    let refuse = |why: String| ("child_call_refused", why);
    let not_a_list = || refuse(format!("{module}:{export}: a call's assets are a list"));
    let beside = call.as_object_mut().and_then(|call| call.remove("assets"));
    let Some(parameter) = parameter else {
        return match beside {
            None => Ok(()),
            Some(Value::Array(items)) if items.is_empty() => Ok(()),
            Some(Value::Array(_)) => Err(refuse(format!("{module}:{export} takes no files"))),
            Some(_) => Err(not_a_list()),
        };
    };
    let request = call.get_mut("payload").and_then(Value::as_object_mut)
        .ok_or_else(|| refuse("serving call has no request object".into()))?;
    let assets = match (beside, request.remove(parameter)) {
        (Some(_), Some(_)) => {
            return Err(refuse(format!("{module}:{export}: its files come by assets= or as its request's {parameter}, not both")));
        }
        (None, None) => vec![],
        (Some(Value::Array(items)), None) | (None, Some(Value::Array(items))) => items,
        _ => return Err(not_a_list()),
    };
    request.insert(parameter.into(), Value::Array(assets));
    Ok(())
}

/// A serving call's request and the model choices it carries (`model_choices`).
fn serving_call(
    call: &Value,
    entrypoint: &str,
) -> Result<(Value, Vec<crate::stored::ModelChoice>), (&'static str, String)> {
    let refuse = |why: &str| ("child_call_refused", format!("serving call {why}"));
    let request = call.get("payload").filter(|p| p.is_object()).ok_or_else(|| refuse("has no request object"))?;
    Ok((request.clone(), model_choices(&call["models"], entrypoint)?))
}

/// A call's choice for each of the callee's slots `<entrypoint>.models.<name>` (null: its
/// parent's): `ref`, a model as `cozy run model.<slot>=` names it or an exact checkpoint (a
/// ModelArtifact; an older Runtime sends the artifact itself), and `lora`, `[{ref, strength}]`
/// as `--lora` names them. Either ref may be a held checkpoint's header, a slot of the caller's own
/// (`Weights.ref`). Without a `ref`, the LoRAs stack onto the parent's choice (`Runs::child`).
fn model_choices(
    models: &Value,
    entrypoint: &str,
) -> Result<Vec<crate::stored::ModelChoice>, (&'static str, String)> {
    use api::model_ref::{self, ModelRef};
    let refuse = |why: String| ("child_call_refused", format!("model choices {why}"));
    if !models.is_null() && !models.is_object() {
        return Err(refuse("must be an object".into()));
    }
    let mut choices = vec![];
    for (name, chosen) in models.as_object().into_iter().flatten() {
        if chosen.is_null() {
            continue;
        }
        if !chosen.is_object() {
            return Err(refuse(format!("for {name}: a choice is {{ref, lora}}")));
        }
        let invalid = |error: api::error::Error| refuse(format!("for {name}: {}", error.message));
        let parameter = format!("{entrypoint}.models.{name}");
        let artifact = if chosen["ref"].is_object() { &chosen["ref"] } else { chosen };
        // A bare `sha256:<header>` is a checkpoint this machine holds: a function's own slot handed on (`Weights.ref`, cl-1281).
        let held = |raw: &str| model_ref::checkpoint(raw.trim()).ok();
        let mut choice = match (&chosen["ref"], &artifact["checkpoint"]) {
            (Value::String(raw), Value::Null) if held(raw).is_some() => api::machine::ModelChoice { parameter, manifest: held(raw).unwrap_or_default(), ..Default::default() },
            (Value::String(raw), Value::Null) => {
                let (base, components) = model_ref::components(raw.trim());
                let mut parsed = ModelRef::parse(base).map_err(invalid)?.choice(&parameter);
                parsed.components = components;
                parsed
            }
            (Value::Object(_) | Value::Null, Value::String(digest)) => api::machine::ModelChoice {
                parameter,
                manifest: model_ref::checkpoint(digest).map_err(invalid)?,
                ..Default::default()
            },
            (Value::Null, Value::Null) => api::machine::ModelChoice { parameter, ..Default::default() },
            _ => return Err(refuse(format!("for {name}: ref is neither a model name nor a ModelArtifact"))),
        };
        if !chosen["lora"].is_null() && !chosen["lora"].is_array() {
            return Err(refuse(format!("for {name}: lora must be a list of {{ref, strength}}")));
        }
        for lora in chosen["lora"].as_array().into_iter().flatten() {
            let raw = lora["ref"].as_str().ok_or_else(|| refuse(format!("for {name}: a LoRA names no ref")))?;
            // None given: its release's, as the machine applies it (`apply_adapters`).
            let strength = match &lora["strength"] {
                Value::Null => String::new(),
                Value::Number(n) => model_ref::strength(&n.to_string()).map_err(invalid)?,
                _ => return Err(refuse(format!("for {name}: a LoRA's strength is not a number"))),
            };
            choice.adapters.push(match held(raw) {
                Some(header) => api::machine::Adapter { manifest: header, strength, ..Default::default() },
                None => ModelRef::parse(raw).map_err(invalid)?.adapter(&strength),
            });
        }
        choices.push(choice);
    }
    crate::runs::choices(choices).map_err(|error| refuse(error.into_message()))
}

/// The child's file inputs: every string of its request naming a file the parent holds (its
/// own inputs, files its earlier children returned, or files it saved), by field path, as the
/// SDK names them.
fn child_inputs(
    input: &Value,
    parent: &Parent,
    received: &HashMap<String, Received>,
) -> Vec<InputFile> {
    fn is_hex_sha256(text: &str) -> bool {
        text.len() == 64 && text.bytes().all(|b| b.is_ascii_hexdigit())
    }
    fn walk(
        value: &Value,
        path: &mut Vec<String>,
        order: u32,
        found: &mut Vec<(String, u32, String)>,
    ) {
        match value {
            Value::String(text) if text.starts_with("sha256:") => {
                found.push((path.join("."), order, text.clone()))
            }
            Value::String(text)
                if path.last().map(String::as_str) == Some("content_digest")
                    && is_hex_sha256(text) =>
            {
                found.push((
                    path.join("."),
                    order,
                    format!("sha256:{}", text.to_ascii_lowercase()),
                ))
            }
            Value::Array(items) => {
                for (index, item) in items.iter().enumerate() {
                    path.push(index.to_string());
                    walk(item, path, index as u32, found);
                    path.pop();
                }
            }
            Value::Object(fields) => {
                for (name, item) in fields {
                    path.push(name.clone());
                    walk(item, path, order, found);
                    path.pop();
                }
            }
            _ => (),
        }
    }
    let mut found = vec![];
    walk(input, &mut vec![], 0, &mut found);
    found
        .into_iter()
        .filter_map(|(input_id, order, digest)| {
            let (length, media_type) = match parent.inputs.iter().find(|i| i.digest == digest) {
                Some(own) => (own.length, own.media_type.clone()),
                None => received
                    .get(&digest)
                    .map(|r| (r.length, r.media_type.clone()))?,
            };
            Some(InputFile {
                input_id,
                digest,
                length,
                media_type,
                order,
            })
        })
        .collect()
}

/// A completed child's result as its parent receives it: each file leaf named by its bytes
/// (`asset_ref` = `digest` = sha256) and granted at a copy in the parent's spool.
/// The files a parent now holds from a child's result, to adopt as its own objects.
type Held = Vec<(PathBuf, tensorfs::format::ObjectRef)>;

fn receive(
    engine: &crate::execution::Engine,
    child_id: &str,
    result: &crate::journal::ResultRecord,
    spool: &Path,
    directory: &Path,
) -> io::Result<(String, Vec<ByteGrant>, Held)> {
    let copy_artifact = |index: usize, dest: &Path| -> io::Result<()> {
        let mut src = engine.open_result(child_id, index)?;
        let mut out = fs::File::create(dest)?;
        io::copy(&mut src, &mut out)?;
        Ok(())
    };
    fn leaves(value: &Value, path: &mut Vec<String>, found: &mut Vec<String>) {
        match value {
            Value::Object(fields) if fields.contains_key("asset_ref") => found.push(path.join(".")),
            Value::Object(fields) => {
                for (name, item) in fields {
                    path.push(name.clone());
                    leaves(item, path, found);
                    path.pop();
                }
            }
            Value::Array(items) => {
                for (index, item) in items.iter().enumerate() {
                    path.push(index.to_string());
                    leaves(item, path, found);
                    path.pop();
                }
            }
            _ => (),
        }
    }
    let mut value = result.value.clone();
    let mut paths = vec![];
    leaves(&value, &mut vec![], &mut paths);
    let (mut grants, mut held) = (vec![], vec![]);
    // Each file the parent now holds, also in its spool as `sha256-<hex>`: it may return it
    // as its own output by the digest it names it by (`device_executor::tree_binding`).
    let mut hold = |local: &Path, sha: &str, length: u64| -> io::Result<()> {
        match fs::hard_link(local, spool.join(format!("sha256-{sha}"))) {
            Err(error) if error.kind() != io::ErrorKind::AlreadyExists => return Err(error),
            _ => (),
        }
        let object = tensorfs::format::ObjectRef { sha256: sha.into(), length };
        held.push((local.to_path_buf(), object));
        Ok(())
    };
    for output_id in paths {
        let pointer = format!("/{}", output_id.replace('.', "/"));
        let node = value
            .pointer_mut(if output_id.is_empty() { "" } else { &pointer })
            .ok_or_else(|| io::Error::other("result leaf vanished"))?;
        let reference = node["asset_ref"].as_str().unwrap_or_default().to_string();
        let binding = result
            .asset_bindings
            .iter()
            .find(|b| b.asset_ref == reference)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "child result file has no binding",
                )
            })?;
        let (artifact_index, artifact) = result
            .artifacts
            .iter()
            .enumerate()
            .find(|(_, a)| a.name == binding.relative_path)
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "child result file is not held")
            })?;
        fs::create_dir_all(directory)?;
        let local = directory.join(format!("{}-{}", grants.len(), artifact.sha256));
        copy_artifact(artifact_index, &local)?;
        hold(&local, &artifact.sha256, artifact.length)?;
        let digest = format!("sha256:{}", artifact.sha256);
        if binding.media_type == api::tree::MEDIA {
            // A tree: its manifest's members materialized as the directory the parent reads.
            let tree = directory.join(format!("{}-tree-{}", grants.len(), artifact.sha256));
            let mut content = 0;
            for (path, object) in crate::trees::parse(&fs::read(&local)?)? {
                let (sha, length) = (object.sha256.as_str(), object.length);
                let relative = Path::new(&path);
                let (member_index, _) = result
                    .artifacts
                    .iter()
                    .enumerate()
                    .find(|(_, a)| a.sha256 == sha && a.length == length)
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "child tree member is not held"))?;
                let target = tree.join(relative);
                fs::create_dir_all(target.parent().unwrap_or(&tree))?;
                copy_artifact(member_index, &target)?;
                hold(&target, sha, length)?;
                content += length;
            }
            node["asset_ref"] = digest.clone().into();
            node["digest"] = digest.clone().into();
            node["size_bytes"] = content.into();
            grants.push(ByteGrant {
                output_id: output_id.clone(),
                kind: "tree".into(),
                digest,
                local: tree,
                length: artifact.length,
                content_bytes: content,
                media_type: binding.media_type.clone(),
            });
            continue;
        }
        node["asset_ref"] = digest.clone().into();
        node["digest"] = digest.clone().into();
        node["size_bytes"] = artifact.length.into();
        node["media_type"] = binding.media_type.clone().into();
        grants.push(ByteGrant {
            output_id: output_id.clone(),
            kind: node["kind"].as_str().unwrap_or_default().into(),
            digest,
            local,
            length: artifact.length,
            content_bytes: artifact.length,
            media_type: binding.media_type.clone(),
        });
    }
    let exact = String::from_utf8(crate::boundary_json::exact(&value)).map_err(io::Error::other)?;
    Ok((exact, grants, held))
}

/// A child call's intent: its callable and its input, numbers exact.
fn child_intent(module: &str, export: &str, input: &Value) -> String {
    let semantic = crate::boundary_json::exact(&json!([module, export, input]));
    format!("sha256:{}", tensorfs::sha256::hex_digest(&semantic))
}


/// One byte to every calling attempt's nudge socket each time anything moved: its calls re-poll.
fn nudge(calls: Weak<Calls>, engine: Arc<Engine>, stopped: Arc<AtomicBool>) {
    let mut seen = engine.observed_epoch();
    loop {
        if stopped.load(Ordering::Acquire) {
            return;
        }
        seen = engine.wait_observed(seen, None);
        if stopped.load(Ordering::Acquire) || seen == u64::MAX {
            return;
        }
        let Some(calls) = calls.upgrade() else {
            return;
        };
        let parents: Vec<Arc<Parent>> = calls.parents.lock().unwrap().values().cloned().collect();
        for parent in parents {
            let table = parent.calls.lock().unwrap();
            if let (Some(mut watcher), false) =
                (table.watcher.as_ref(), table.by_index.is_empty())
            {
                // A full socket already holds a nudge; one is enough.
                let _ = watcher.write(&[0]);
            }
        }
    }
}

/// Journals a settled child as a `call` event on its root run, the log `run watch` reads, however
/// deep it sits (its `request`, `<root>/0/1`, says where): the callee, the author's label, how it
/// ended and when, and what its executor measured. True once it is in the root's log, or the root
/// has ended and takes no more.
fn record_call(
    engine: &Engine,
    parent: &Parent,
    index: u64,
    call: &ChildCall,
    record: &Execution,
) -> bool {
    let (status, error_code, error) = match record.state {
        State::Completed => ("succeeded", String::new(), String::new()),
        State::Canceled => ("canceled", "child_canceled".into(), "the child run was canceled".into()),
        _ => match Failure::decode(record.failure.as_deref().unwrap_or_default()) {
            Ok(failure) => ("failed", failure.code, failure.message),
            Err(error) => {
                crate::private_io::warning(engine, &parent.id, format_args!("invalid child failure record: {error}"));
                return false;
            }
        },
    };
    let measurements = engine
        .read_journal(|journal| journal.measurements(&record.id))
        .ok()
        .flatten()
        .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
        .unwrap_or(Value::Null);
    let body = json!({
        "request": call.request, "parent": parent.request, "index": index,
        "attempt": record.attempt.max(1), "module": call.module, "export": call.function,
        "label": call.label, "status": status, "error_code": error_code, "error": error,
        "called_unix_ms": record.accepted_at_ms, "finished_unix_ms": record.finished_at_ms,
        "measurements": measurements, "computation_digest": record.memo.computation,
        "memoized": record.memo.memoized, "unmemoized": record.memo.unmemoized,
        "memo_basis": record.memo.basis,
    });
    let root = Some(record.invocation.root.as_str()).filter(|root| !root.is_empty()).unwrap_or(&parent.id);
    match engine.append_call(root, &record.id, &crate::boundary_json::exact(&body)) {
        Ok(_) => true,
        Err(error) => {
            crate::private_io::warning(engine, &parent.id, format_args!("call {index}: {error}"));
            false
        }
    }
}

/// A failed child's whole traceback, from its triage bundle; empty when it kept none.
fn child_traceback(engine: &Engine, child: &str) -> String {
    let bundle = engine.triage(child).ok().flatten();
    bundle.and_then(|(_, bundle)| crate::triage::detail(&bundle)).unwrap_or_default()
}

#[cfg(test)]
mod wasm_invocable_tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn invocables_unifies_wasm_and_builtin_callables_with_canonical_schema_hashes() {
        let own_iface = json!({
            "format": "cozy.package/1",
            "package": "acme/demo-wasm",
            "release": "0.1.0",
            "module": { "sha256": "a".repeat(64), "length": 16, "world": "cozy:plugin@0.2.0" },
            "functions": [{
                "name": "run",
                "accelerator": false,
                "request": { "fields": [{ "name": "prompt", "type": "str", "wire": "required" }] },
                "result": { "fields": [{ "name": "text", "type": "str" }] }
            }]
        });
        let child_wasm_iface = json!({
            "format": "cozy.package/1",
            "package": "acme/child-wasm",
            "release": "0.2.0",
            "module": { "sha256": "b".repeat(64), "length": 16, "world": "cozy:plugin@0.2.0" },
            "functions": [
                {
                    "name": "apply",
                    "accelerator": false,
                    "request": { "fields": [{ "name": "strength", "type": "float", "wire": "optional", "default": 0.5 }] },
                    "result": { "fields": [{ "name": "image", "type": { "asset": "image" } }] }
                },
                {
                    "name": "private_step",
                    "internal": true,
                    "accelerator": false,
                    "request": { "fields": [] },
                    "result": { "fields": [] }
                }
            ]
        });
        let child_inst = crate::journal::Installation {
            actor: "alice".into(),
            alias: "inst-child-wasm".into(),
            generation: "2".repeat(32),
            package: "acme/child-wasm".into(),
            release: "0.2.0".into(),
            interface: serde_json::to_vec(&child_wasm_iface).unwrap(),
            ..Default::default()
        };
        let gen = crate::catalog::Generation {
            identity: "gen-wasm".into(),
            package: "acme/demo-wasm".into(),
            version: "0.1.0".into(),
            application: "wasm:app".into(),
            native_executor: Some(crate::native_executor::NativeExecutor::StrassenWasm {
                binary: PathBuf::from("/usr/bin/cozy-runtime"),
                multi_call: false,
                wasm_module: PathBuf::from("/tmp/module.wasm"),
                wasm_sha256: "a".repeat(64),
                uses_custom_gpu_kernels: false,
            }),
            dependencies: vec![],
            interface: own_iface.clone(),
            source_digest: String::new(),
            environment: String::new(),
        };

        let (rows, callables) = invocables(&gen, "wasm:app", &own_iface, Some("run"), &[child_inst]);
        let own_callee = callables
            .get(&("acme/demo-wasm".into(), "run".into()))
            .and_then(Option::as_ref)
            .expect("own package callable must be registered");
        assert_eq!(
            own_callee.release, None,
            "own package callable must leave release=None so dev self-helper calls never fail (P2-2)"
        );
        let child_callee = callables
            .get(&("acme/child-wasm".into(), "apply".into()))
            .and_then(Option::as_ref)
            .expect("wasm generation must expose actor-installed sibling .wasm package");
        assert_eq!(child_callee.installation.as_deref(), Some("inst-child-wasm"));
        assert_eq!(child_callee.entrypoint, "apply");
        let expected_child_hash =
            api::interface::function_schema_hash("acme/child-wasm", &child_wasm_iface["functions"][0])
                .expect("canonical schema_hash");
        assert_eq!(
            child_callee.schema_hash.as_deref(),
            Some(expected_child_hash.as_str()),
            "sibling .wasm callee must carry canonical function_schema_hash"
        );
        assert!(
            !callables.contains_key(&("acme/child-wasm".into(), "private_step".into())),
            "another package's internal entrypoint must not be exposed"
        );
        assert!(
            callables.contains_key(&("flux_3_klein".into(), "generate_turbo".into())),
            "wasm generation should expose built-in flux_3_klein:generate_turbo"
        );
        assert!(
            callables.contains_key(&("_/flux.3-klein".into(), "generate_turbo".into())),
            "wasm generation should expose package-keyed _/flux.3-klein:generate_turbo"
        );
        let child_row = rows
            .iter()
            .find(|r| r.package == "acme/child-wasm" && r.export == "apply")
            .expect("CallInterface row must be emitted for installed .wasm callee");
        assert_eq!(child_row.schema_hash, expected_child_hash);

        // Per-entrypoint scoping & honest uninstalled release hashes (`P1-2`):
        // - `entry_a` pins `acme/remote-a` with `schema_hash`; `entry_b` declares `acme/remote-b`
        //   without `schema_hash` -> no fabricated empty-stub hash, and `entry_a` must not leak into `entry_b`.
        let multi_iface = json!({
            "format": "cozy.package/1",
            "package": "acme/multi",
            "release": "0.1.0",
            "module": { "sha256": "a".repeat(64), "length": 16, "world": "cozy:plugin@0.2.0" },
            "functions": [
                {
                    "name": "entry_a",
                    "accelerator": false,
                    "request": { "fields": [] },
                    "result": { "fields": [] },
                    "calls": [{ "package": "acme/remote-a", "function": "go", "release": "1.0.0", "schema_hash": "1122334455667788" }]
                },
                {
                    "name": "entry_b",
                    "accelerator": false,
                    "request": { "fields": [] },
                    "result": { "fields": [] },
                    "calls": [{ "package": "acme/remote-b", "function": "go", "release": "2.0.0" }]
                }
            ]
        });
        let multi_gen = crate::catalog::Generation {
            package: "acme/multi".into(),
            interface: multi_iface.clone(),
            ..gen
        };
        let (rows_a, callables_a) = invocables(&multi_gen, "wasm:app", &multi_iface, Some("entry_a"), &[]);
        let remote_a = callables_a
            .get(&("acme/remote-a".into(), "go".into()))
            .and_then(Option::as_ref)
            .expect("entry_a must see its declared acme/remote-a");
        assert_eq!(remote_a.schema_hash.as_deref(), Some("1122334455667788"));
        assert!(remote_a.uninstalled_declared_release);
        assert!(
            !callables_a.contains_key(&("acme/remote-b".into(), "go".into())),
            "entry_a must not inherit entry_b's declared calls"
        );
        assert!(rows_a.iter().any(|r| r.package == "acme/remote-a" && r.schema_hash == "1122334455667788"));

        let (rows_b, callables_b) = invocables(&multi_gen, "wasm:app", &multi_iface, Some("entry_b"), &[]);
        let remote_b = callables_b
            .get(&("acme/remote-b".into(), "go".into()))
            .and_then(Option::as_ref)
            .expect("entry_b must see its declared acme/remote-b");
        assert_eq!(
            remote_b.schema_hash, None,
            "unpinned uninstalled release must not fabricate a fake empty-stub schema_hash"
        );
        assert!(remote_b.uninstalled_declared_release);
        assert!(
            !callables_b.contains_key(&("acme/remote-a".into(), "go".into())),
            "entry_b must not inherit entry_a's declared calls"
        );
        let row_b = rows_b
            .iter()
            .find(|r| r.package == "acme/remote-b" && r.export == "go")
            .expect("CallInterface row for remote-b");
        assert!(row_b.schema_hash.is_empty());
    }

    #[test]
    fn gpu_grant_ledger_tracks_a_to_b_to_a_suspension_reacquire_and_refusals() {
        let mut ledger = GpuGrantLedger {
            lane_capacity: Some(1),
            ..Default::default()
        };
        let parent_a = RunKey::new(None, "run-parent-a");
        let child_b = RunKey::new(None, "run-child-b");
        const PINNED_A: u64 = 512 << 20;
        const PINNED_B: u64 = 256 << 20;

        // Parent A admitted on the single GPU.
        ledger.register(parent_a.clone(), PINNED_A);
        let c0 = ledger.snapshot();
        assert_eq!(c0.active_grants, 1);
        assert_eq!(c0.active_pinned_bytes, PINNED_A);
        assert_eq!(c0.suspended_grants, 0);

        // Parent A releases GPU lane before awaiting child B.
        let token = ledger
            .release_for_wait(&parent_a, "run-parent-a", PINNED_A)
            .expect("first release succeeds");
        let c1 = ledger.snapshot();
        assert_eq!(c1.active_grants, 0);
        assert_eq!(c1.active_pinned_bytes, 0);
        assert_eq!(c1.suspended_grants, 1);
        assert_eq!(c1.suspended_pinned_bytes, PINNED_A);
        assert_eq!(c1.release_count, 1);

        // Double release while already suspended is refused explicitly.
        assert!(ledger
            .release_for_wait(&parent_a, "run-parent-a", PINNED_A)
            .is_err());
        assert_eq!(ledger.snapshot().refused_count, 1);

        // Child B is admitted onto the freed single GPU while A is suspended.
        ledger.register(child_b.clone(), PINNED_B);
        assert_eq!(ledger.snapshot().active_grants, 1);
        assert_eq!(ledger.snapshot().active_pinned_bytes, PINNED_B);

        // Parent A cannot reacquire while B still holds the single-GPU lane.
        assert_eq!(
            ledger
                .try_reacquire(&parent_a, &token)
                .expect("capacity contention returns Ok(None)"),
            None
        );

        // Wrong grant token is refused explicitly.
        assert!(ledger.try_reacquire(&parent_a, "wrong-token").is_err());
        assert_eq!(ledger.snapshot().refused_count, 2);

        // Child B finishes and frees the GPU lane; parent A reacquires cleanly.
        ledger.unregister(&child_b);
        let reacquired = ledger
            .try_reacquire(&parent_a, &token)
            .expect("reacquire succeeds once lane is free");
        assert_eq!(reacquired.as_deref(), Some(token.as_str()));
        let c2 = ledger.snapshot();
        assert_eq!(c2.active_grants, 1);
        assert_eq!(c2.active_pinned_bytes, PINNED_A);
        assert_eq!(c2.suspended_grants, 0);
        assert_eq!(c2.suspended_pinned_bytes, 0);
        assert_eq!(c2.reacquire_count, 1);

        ledger.unregister(&parent_a);
        assert_eq!(ledger.snapshot().active_grants, 0);
        assert_eq!(ledger.snapshot().active_pinned_bytes, 0);
    }

    #[test]
    fn gpu_release_refuses_degree_ge_1_until_pool_release_is_real_and_allows_deviceless_degree_0() {
        let gpu_grants = Mutex::new(GpuGrantLedger::default());
        let gpu_grants_cv = Condvar::new();
        let parent_key = RunKey::new(None, "run-parent-gpu");
        gpu_grants.lock().unwrap().register(parent_key.clone(), 512 << 20);

        // degree == 0 (deviceless / workflow-only parent): returns `no_grant_held` cleanly.
        let deviceless = handle_gpu_release_with_ledger(
            &gpu_grants,
            &gpu_grants_cv,
            1,
            0,
            false,
            &parent_key,
            "run-parent-wf",
            0,
        )
        .expect("degree == 0 must return no_grant_held");
        assert!(deviceless.ok);
        assert_eq!(deviceless.state, "no_grant_held");
        assert_eq!(gpu_grants.lock().unwrap().snapshot().refused_count, 0);

        // degree == 1 with Pool::release unimplemented (`pool_supports_suspension == false`):
        // MUST refuse loudly before child work can strand the GPU (never lie with "released"!).
        let err1 = handle_gpu_release_with_ledger(
            &gpu_grants,
            &gpu_grants_cv,
            2,
            1,
            false,
            &parent_key,
            "run-parent-gpu",
            512 << 20,
        )
        .expect_err("degree == 1 must refuse when Pool::release is a no-op");
        assert_eq!(err1.0, "gpu_release_refused");
        assert_eq!(err1.1, GPU_PARENT_SUSPENSION_UNSUPPORTED);
        let snap1 = gpu_grants.lock().unwrap().snapshot();
        assert_eq!(snap1.active_grants, 1);
        assert_eq!(snap1.suspended_grants, 0);
        assert_eq!(snap1.refused_count, 1);

        // degree >= 2 also refuses loudly with the exact same gpu_release_refused contract.
        let err2 = handle_gpu_release_with_ledger(
            &gpu_grants,
            &gpu_grants_cv,
            3,
            2,
            false,
            &parent_key,
            "run-parent-gang",
            512 << 20,
        )
        .expect_err("degree == 2 must refuse when Pool::release is a no-op");
        assert_eq!(err2.0, "gpu_release_refused");
        assert_eq!(err2.1, GPU_PARENT_SUSPENSION_UNSUPPORTED);
        assert_eq!(gpu_grants.lock().unwrap().snapshot().refused_count, 2);

        // When Pool::release IS implemented (`pool_supports_suspension == true`):
        // - degree == 1 succeeds with `state == "released"` and a non-empty grant token!
        // - degree >= 2 (multi-GPU gang) STILL refuses loudly with `gpu_release_refused`!
        let ok1 = handle_gpu_release_with_ledger(
            &gpu_grants,
            &gpu_grants_cv,
            4,
            1,
            true,
            &parent_key,
            "run-parent-gpu",
            512 << 20,
        )
        .expect("degree == 1 must succeed when Pool::release is implemented");
        assert!(ok1.ok);
        assert_eq!(ok1.state, "released");
        assert!(!ok1.result.is_empty());
        assert_eq!(gpu_grants.lock().unwrap().snapshot().suspended_grants, 1);

        // Rollback restores active grant cleanly if Pool::release declines downstream.
        gpu_grants
            .lock()
            .unwrap()
            .rollback_release(&parent_key, &ok1.result);
        assert_eq!(gpu_grants.lock().unwrap().snapshot().active_grants, 1);
        assert_eq!(gpu_grants.lock().unwrap().snapshot().suspended_grants, 0);

        let gang_key = RunKey::new(None, "run-parent-gang-2");
        let gang_err = handle_gpu_release_with_ledger(
            &gpu_grants,
            &gpu_grants_cv,
            5,
            2,
            true,
            &gang_key,
            "run-parent-gang-2",
            512 << 20,
        )
        .expect_err("multi-GPU gang parent must still refuse single-rank release");
        assert_eq!(gang_err.0, "gpu_release_refused");
        assert!(gang_err.1.contains("multi-GPU"));
    }

    #[test]
    fn child_inputs_discovers_hex_content_digest_on_image_handles() {
        let hex = "a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90";
        let sha = format!("sha256:{hex}");
        let parent = Parent {
            key: RunKey::new(None, "run-parent"),
            id: "run-parent".into(),
            request: "req-parent".into(),
            actor: "actor".into(),
            spool: PathBuf::from("/tmp"),
            callables: HashMap::new(),
            pure: false,
            pure_callables: std::collections::HashSet::new(),
            inputs: vec![InputFile {
                input_id: "image".into(),
                digest: sha.clone(),
                length: 2048,
                media_type: "image/png".into(),
                order: 0,
            }],
            calls: Mutex::new(CallTable::default()),
        };
        let payload = json!({
            "image": {
                "artifact_id": "img-1-a1b2c3d4e5f60718",
                "media_type": "image/png",
                "width": 64,
                "height": 64,
                "content_digest": hex,
                "byte_len": 2048,
                "byte_grant": "grant:img:1:a1b2c3d4e5f60718"
            }
        });
        let discovered = child_inputs(&payload, &parent, &HashMap::new());
        assert_eq!(discovered.len(), 1);
        assert_eq!(discovered[0].digest, sha);
        assert_eq!(discovered[0].length, 2048);
        assert_eq!(discovered[0].media_type, "image/png");
    }

    #[test]
    fn child_call_schema_hash_enforces_identical_strict_admission_for_wasm_and_builtins() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (engine_dir, gens_dir) = (dir.path().join("engine"), dir.path().join("gens"));
        std::fs::create_dir_all(&engine_dir).unwrap();
        std::fs::create_dir_all(&gens_dir).unwrap();
        let store = crate::storage::open(&dir.path().join("store")).unwrap();
        let machine = crate::origin::Machine::new(store.clone(), None).unwrap();
        let service =
            crate::service::Service::open(&engine_dir, &gens_dir, 1, store.clone()).unwrap();
        let runs = Arc::new(crate::runs::Runs {
            objects: Arc::new(crate::objects::Objects::new(service.engine.clone())),
            publisher: crate::published::Publisher::new(machine.clone()),
            service: service.clone(),
            own_hub: None,
            contexts: Default::default(),
            projection: Default::default(),
            workflows: Arc::new(crate::workflows::WorkflowManager::new()),
            need_fetches: Default::default(),
        });
        let calls = Calls::configure(&service, machine, Some(&runs)).unwrap();

        let expected_hash = "0123456789abcdef";
        let wasm_fn = json!({
            "name": "apply",
            "accelerator": false,
            "request": { "fields": [{ "name": "strength", "type": "float", "wire": "optional", "default": 0.5 }] },
            "result": { "fields": [{ "name": "text", "type": "str" }] }
        });
        let wasm_child_hash =
            api::interface::function_schema_hash("acme/child-wasm", &wasm_fn).unwrap();

        let mut typed_callables: Callables = HashMap::new();
        typed_callables.insert(
            ("_/flux.3-klein".into(), "generate_turbo".into()),
            Some(Callee {
                package: "_/flux.3-klein".into(),
                application: "flux_3_klein:app".into(),
                entrypoint: "generate_turbo".into(),
                installation: None,
                release: None,
                digest: None,
                files: None,
                schema_hash: Some(expected_hash.into()),
                uninstalled_declared_release: false,
            }),
        );
        typed_callables.insert(
            ("acme/child-wasm".into(), "apply".into()),
            Some(Callee {
                package: "acme/child-wasm".into(),
                application: "wasm:app".into(),
                entrypoint: "apply".into(),
                installation: Some("inst-child".into()),
                release: Some("0.1.0".into()),
                digest: None,
                files: None,
                schema_hash: Some(wasm_child_hash.clone()),
                uninstalled_declared_release: false,
            }),
        );
        typed_callables.insert(
            ("_/legacy.unhashed".into(), "run".into()),
            Some(Callee {
                package: "_/legacy.unhashed".into(),
                application: "legacy_unhashed:app".into(),
                entrypoint: "run".into(),
                installation: None,
                release: None,
                digest: None,
                files: None,
                schema_hash: None,
                uninstalled_declared_release: false,
            }),
        );

        let parent = Arc::new(Parent {
            key: RunKey::new(None, "run-parent"),
            id: "run-parent".into(),
            request: "req-parent".into(),
            actor: "actor".into(),
            spool: dir.path().join("spool-parent"),
            callables: typed_callables,
            pure: false,
            pure_callables: std::collections::HashSet::new(),
            inputs: vec![],
            calls: Mutex::new(CallTable::default()),
        });

        let send_call = |seq: u64, module: &str, export: &str, typed: bool, schema_hash: &str| {
            let mut frame = Frame::default();
            frame.seq = seq;
            frame.request = Some(Request::ChildCall(executor_api::ChildCall {
                call_index: seq,
                module: module.into(),
                export: export.into(),
                typed,
                schema_hash: schema_hash.into(),
                payload: r#"{"payload":{"prompt":"fox"},"models":{}}"#.into(),
                progress_label: format!("{module}:{export}"),
                saved: vec![],
            }));
            calls.seam(&parent, &frame).expect("seam returns answer").0
        };

        // 1. Missing schema_hash -> refused BEFORE admission with `schema_mismatch` (regardless of `typed`)!
        let missing = send_call(1, "_/flux.3-klein", "generate_turbo", true, "");
        assert!(!missing.ok);
        assert_eq!(missing.code, "schema_mismatch");
        assert!(missing.detail.contains("missing required schema_hash"));

        let missing_untyped = send_call(2, "acme/child-wasm", "apply", false, "");
        assert!(!missing_untyped.ok);
        assert_eq!(missing_untyped.code, "schema_mismatch");

        // 2. Wrong schema_hash -> refused BEFORE admission with `schema_mismatch`!
        let wrong = send_call(3, "_/flux.3-klein", "generate_turbo", true, "deadbeefcafebabe");
        assert!(!wrong.ok);
        assert_eq!(wrong.code, "schema_mismatch");
        assert!(wrong.detail.contains("deadbeefcafebabe") && wrong.detail.contains(expected_hash));

        // 3. Call targeting callee with NO declared schema_hash -> refused with `schema_mismatch`!
        let callee_missing = send_call(4, "_/legacy.unhashed", "run", true, expected_hash);
        assert!(!callee_missing.ok);
        assert_eq!(callee_missing.code, "schema_mismatch");
        assert!(callee_missing.detail.contains("callee declares no schema_hash"));

        // 4. Matching built-in schema_hash -> PASSES schema admission!
        let matched_builtin = send_call(5, "_/flux.3-klein", "generate_turbo", true, expected_hash);
        assert_ne!(matched_builtin.code, "schema_mismatch");
        assert_eq!(matched_builtin.code, "child_call_refused");

        // 5. Matching canonical `.wasm` schema_hash -> PASSES schema admission identically!
        let matched_wasm = send_call(6, "acme/child-wasm", "apply", true, &wasm_child_hash);
        assert_ne!(
            matched_wasm.code, "schema_mismatch",
            "matching canonical wasm schema_hash must pass admission, got: {} ({})",
            matched_wasm.code, matched_wasm.detail
        );
        assert_eq!(matched_wasm.code, "child_call_refused");

        // 6. Mismatched `.wasm` schema_hash -> refused with `schema_mismatch`!
        let wrong_wasm = send_call(7, "acme/child-wasm", "apply", true, "badbadbadbad0000");
        assert!(!wrong_wasm.ok);
        assert_eq!(wrong_wasm.code, "schema_mismatch");

        calls.stop(&service.engine);
    }

    #[test]
    fn overall_progress_recovers_from_stale_prior_across_denoise_decode() {
        let step_frame = |stage: &str, pos: Option<u64>, total: Option<u64>, frac: Option<f64>, step_ms: Option<f64>| Frame {
            stage: stage.into(),
            position: pos,
            total,
            stage_fraction: frac,
            step_ms,
            ..Frame::default()
        };

        // 1. Stale 12s uncapped prior vs 200s 40-step capped run (`cl-1452`):
        // pre-denoise overrun must not latch 0.99 across steps 1/40 and 20/40.
        let mut stale = Seen::default();
        let started = 1_000_000u64;
        let prior_12s = 12_000.0;
        // Encoding prompt exceeds 12s prior -> None instead of latching 0.99.
        assert_eq!(
            stale.overall_at(started, prior_12s, started + 15_000, &step_frame("encoding prompt", None, None, None, None), None),
            None
        );
        // Step 1/40 arrives immediately upon entering denoising with 4.5s step_ms -> ~10%, NOT 99%.
        let s1 = stale
            .overall_at(started, prior_12s, started + 19_500, &step_frame("denoising", Some(1), Some(40), Some(0.025), Some(4_500.0)), None)
            .expect("step 1/40 paced overall");
        assert!(s1 > 0.05 && s1 < 0.25, "step 1/40 overall should reflect remaining 39 steps, got {s1}");
        // Step 20/40 at 4.5s steady -> ~54%, NOT 99%.
        let s20 = stale
            .overall_at(started, prior_12s, started + 105_000, &step_frame("denoising", Some(20), Some(40), Some(0.5), Some(4_500.0)), Some(4_500.0))
            .expect("step 20/40 paced overall");
        assert!(s20 > 0.45 && s20 < 0.70, "step 20/40 overall should reflect remaining 20 steps, got {s20}");
        // Step 40/40 completes denoising; decode epilogue remains < 1.0 (separate from terminal output publication).
        let s40 = stale
            .overall_at(started, prior_12s, started + 195_000, &step_frame("denoising", Some(40), Some(40), Some(1.0), Some(4_500.0)), Some(4_500.0))
            .expect("step 40/40 overall");
        assert_eq!(s40, OVERALL_UNDER);
        let decode = stale
            .overall_at(started, prior_12s, started + 199_000, &step_frame("decoding", None, None, None, None), None)
            .expect("decode epilogue overall");
        assert_eq!(decode, OVERALL_UNDER);

        // 2. Stale prior when step 1/40 arrives without step_ms at stage entry -> omits overall_fraction
        //    so Calcifer falls back to counted stage progress (0.025) instead of 0.99.
        let mut unmeasured = Seen::default();
        assert_eq!(
            unmeasured.overall_at(started, prior_12s, started + 15_000, &step_frame("denoising", Some(1), Some(40), Some(0.025), None), None),
            None
        );

        // 3. Healthy accurate prior (100s) preserves separate stage vs overall semantics across 1/40, 20/40, 40/40, decode.
        let mut healthy = Seen::default();
        let prior_100s = 100_000.0;
        let h1 = healthy.overall_at(started, prior_100s, started + 12_000, &step_frame("denoising", Some(1), Some(40), Some(0.025), Some(2_000.0)), None).unwrap();
        let h20 = healthy.overall_at(started, prior_100s, started + 50_000, &step_frame("denoising", Some(20), Some(40), Some(0.5), Some(2_000.0)), Some(2_000.0)).unwrap();
        let h40 = healthy.overall_at(started, prior_100s, started + 90_000, &step_frame("denoising", Some(40), Some(40), Some(1.0), Some(2_000.0)), Some(2_000.0)).unwrap();
        let hdec = healthy.overall_at(started, prior_100s, started + 95_000, &step_frame("decoding", None, None, None, None), None).unwrap();
        assert!((h1 - 0.12).abs() < 1e-6);
        assert!((h20 - 0.50).abs() < 1e-6);
        assert!((h40 - 0.90).abs() < 1e-6);
        assert!((hdec - 0.95).abs() < 1e-6);
    }

    #[cfg(unix)]
    #[test]
    fn builtin_describe_publishes_real_schema_hash_and_validates_typed_child_call() {
        use std::os::unix::fs::PermissionsExt;

        // GEMINI-NEXT-11 §4 #6: Built-in callees whose stored interface omits `schema_hash`
        // resolve their real `OperationDescriptor::schema_hash` from `<runtime> --describe`
        // inside `invocables()` so typed child calls (`Request::spawn`) pass strict validation.
        let dir = tempfile::tempdir().expect("tempdir");
        let script = dir.path().join("mock-cozy-describe.sh");
        let describe_doc = json!({
            "format": "cozy.describe/1",
            "packages": [
                {
                    "interface": {
                        "package": "_/flux.3-klein",
                        "functions": [
                            { "name": "image", "schema_hash": "aabbccdd11223344" }
                        ]
                    }
                },
                {
                    "interface": {
                        "package": "_/qwen-image-2",
                        "functions": [
                            { "name": "generate", "schema_hash": "5566778899aabbcc" }
                        ]
                    }
                }
            ]
        })
        .to_string();
        std::fs::write(
            &script,
            format!("#!/bin/sh\nif [ \"$1\" = \"--describe\" ]; then\n  printf '%s\\n' '{describe_doc}'\n  exit 0\nfi\nexit 1\n"),
        )
        .expect("write mock describe script");
        let mut perms = std::fs::metadata(&script).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&script, perms).unwrap();

        // 1. Native Strassen generation (`_/flux.3-klein`) whose raw manifest has no pre-stamped
        //    `schema_hash`: `invocables` resolves the real `--describe` hash!
        let klein = api::builtins::find("flux.3-klein").expect("flux.3-klein builtin");
        let raw_klein_iface = klein.spec.to_package_manifest_json();
        let native_gen = crate::catalog::Generation {
            identity: "gen-native-test".into(),
            package: klein.package.into(),
            version: klein.release.into(),
            application: klein.application.into(),
            native_executor: Some(crate::native_executor::NativeExecutor::Strassen(script.clone())),
            dependencies: vec![],
            interface: raw_klein_iface.clone(),
            source_digest: String::new(),
            environment: String::new(),
        };
        let (_, native_callables) =
            invocables(&native_gen, klein.application, &raw_klein_iface, None, &[]);
        let resolved_klein_hash = &native_callables
            .get(&("_/flux.3-klein".into(), "image".into()))
            .and_then(Option::as_ref)
            .expect("built-in callee _/flux.3-klein.image must be registered")
            .schema_hash;
        assert_eq!(
            resolved_klein_hash.as_deref(),
            Some("aabbccdd11223344"),
            "built-in callee must carry exact --describe schema_hash"
        );
        verify_child_schema_hash(
            "_/flux.3-klein",
            "image",
            "aabbccdd11223344",
            resolved_klein_hash.as_deref(),
        )
        .expect("typed child call with matching built-in schema_hash must succeed");
        let mismatch = verify_child_schema_hash(
            "_/flux.3-klein",
            "image",
            "deadbeefcafebabe",
            resolved_klein_hash.as_deref(),
        )
        .expect_err("typed child call with mismatched schema_hash must fail");
        assert_eq!(mismatch.0, "schema_mismatch");

        // 2. Wasm generation calling built-in `_/qwen-image-2/generate`: resolves `--describe` hash too!
        let own_iface = json!({
            "format": "cozy.package/1",
            "package": "acme/my-wasm",
            "release": "0.1.0",
            "functions": []
        });
        let wasm_gen = crate::catalog::Generation {
            identity: "gen-wasm-test".into(),
            package: "acme/my-wasm".into(),
            version: "0.1.0".into(),
            application: "my_wasm:app".into(),
            native_executor: Some(crate::native_executor::NativeExecutor::StrassenWasm {
                binary: script,
                multi_call: false,
                wasm_module: dir.path().join("module.wasm"),
                wasm_sha256: "0".repeat(64),
                uses_custom_gpu_kernels: false,
            }),
            dependencies: vec![],
            interface: own_iface.clone(),
            source_digest: String::new(),
            environment: String::new(),
        };
        let (_, wasm_callables) = invocables(&wasm_gen, "my_wasm:app", &own_iface, None, &[]);
        let resolved_qwen_hash = &wasm_callables
            .get(&("_/qwen-image-2".into(), "generate".into()))
            .and_then(Option::as_ref)
            .expect("wasm built-in callee _/qwen-image-2.generate must be registered")
            .schema_hash;
        assert_eq!(resolved_qwen_hash.as_deref(), Some("5566778899aabbcc"));
        verify_child_schema_hash(
            "_/qwen-image-2",
            "generate",
            "5566778899aabbcc",
            resolved_qwen_hash.as_deref(),
        )
        .expect("typed wasm child call to built-in package must pass schema_hash validation");
    }
}
