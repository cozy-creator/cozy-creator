//! In-process execution of weightless `cozy:package@0.3.0` `.wasm` packages on Engine's unified
//! `/v1/runs` pipeline (`cl-1497`).
//!
//! Weightless `.wasm` packages (`accelerator: false` / zero GPU model slots, not
//! `uses_custom_gpu_kernels`) run directly inside Engine with:
//! - zero GPU lease (`degree == 0`),
//! - multi-module `CompiledPackage` caching by `wasm_sha256` (`CompiledPackageCache`),
//! - direct 0ms-hop local child dispatch via `Runs::child_package_call` with bounded parallel
//!   `call-batch` concurrency,
//! - actor-scoped `memo-get`/`memo-put` backed by `MemoStore` + Engine's `Objects` store,
//! - `discover` and `guide` backed by Engine's catalog + `api::guides`,
//! - live `write-output`/`emit-output` registered as standard `/v1/runs/{id}/outputs/{name}`
//!   products,
//! - `progress`, `log`, and `report-preview` streamed onto the run's `/v1/runs/{id}/events` SSE,
//! - RAII artifact lease cleanup on drop, and
//! - immediate cancellation & timeout propagation to both Wasmtime epoch watchdog and all active
//!   child runs.

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::fs::{self, OpenOptions};
use std::io::{self, Read as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use api::machine as v1;
use cozy_wasm_host::{
    ArtifactDescriptor, CallOutput, CallSpec, CancelSignal, CompiledPackage, EventSink, HostError,
    MAX_RESULT_JSON_BYTES, PackageHostBackend, PackageInvokeContext, WasmError, WasmHostEvent,
    WasmSandboxConfig, default_discover, default_guide, validate_output_name,
};
use executor_api::StagedInputs;
use serde_json::{Value, json};
use tensorfs::format::ObjectRef;
use tensorfs::sha256;

use crate::calls::Calls;
use crate::catalog::HeldGeneration;
use crate::execution::{Engine, Spool};
use crate::gpu_service::Pool;
use crate::journal::{AssetBinding, Execution, Failure, InputFile, Outcome, State};
use crate::runs::{OutputSnapshot, Runs};
use crate::sealed_vault::RunKey;

/// Maximum compiled `.wasm` packages retained in Engine's in-process LRU cache.
const MAX_CACHED_PACKAGES: usize = 64;

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as i64)
}

/// Bounded in-process cache of compiled `cozy:package@0.3.0` components keyed by lowercase 64-hex
/// `wasm_sha256`, plus an active-run cancellation registry for clean Engine shutdown.
#[derive(Default)]
pub(crate) struct CompiledPackageCache {
    entries: Mutex<HashMap<String, (Arc<CompiledPackage>, u64)>>,
    use_seq: AtomicU64,
    active_cancels: Mutex<HashMap<u64, CancelSignal>>,
    cancel_seq: AtomicU64,
}

impl CompiledPackageCache {
    /// Fetch a cached [`CompiledPackage`] for `wasm_sha256` or compile it safely from `wasm_path`.
    /// Returns `(package, cache_hit)`.
    pub(crate) fn get_or_compile(
        &self,
        wasm_path: &Path,
        wasm_sha256: &str,
        sandbox: WasmSandboxConfig,
    ) -> Result<(Arc<CompiledPackage>, bool), WasmError> {
        let key = wasm_sha256
            .trim()
            .strip_prefix("sha256:")
            .unwrap_or(wasm_sha256.trim())
            .to_ascii_lowercase();
        if key.len() == 64 {
            let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((pkg, seq)) = entries.get_mut(&key) {
                *seq = self.use_seq.fetch_add(1, Ordering::Relaxed) + 1;
                return Ok((Arc::clone(pkg), true));
            }
        }
        let compiled = Arc::new(CompiledPackage::from_file(
            wasm_path,
            (!key.is_empty()).then_some(key.as_str()),
            sandbox,
        )?);
        let actual_key = compiled.sha256().to_owned();
        let seq = self.use_seq.fetch_add(1, Ordering::Relaxed) + 1;
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((existing, existing_seq)) = entries.get_mut(&actual_key) {
            *existing_seq = seq;
            return Ok((Arc::clone(existing), true));
        }
        if entries.len() >= MAX_CACHED_PACKAGES {
            if let Some(victim) = entries
                .iter()
                .min_by_key(|(_, (_, s))| *s)
                .map(|(k, _)| k.clone())
            {
                entries.remove(&victim);
            }
        }
        entries.insert(actual_key, (Arc::clone(&compiled), seq));
        Ok((compiled, false))
    }

    /// Register an active invocation's cancel signal so [`Self::cancel_all`] interrupts it on shutdown.
    fn register_active(&self, signal: CancelSignal) -> u64 {
        let token = self.cancel_seq.fetch_add(1, Ordering::Relaxed) + 1;
        self.active_cancels
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(token, signal);
        token
    }

    fn unregister_active(&self, token: u64) {
        self.active_cancels
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&token);
    }

    /// Cancel every currently executing in-process `.wasm` run (called by `Pool::stop`).
    pub(crate) fn cancel_all(&self) {
        let signals: Vec<CancelSignal> = self
            .active_cancels
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .cloned()
            .collect();
        for signal in signals {
            signal.cancel();
        }
    }

    #[cfg(test)]
    pub(crate) fn cached_count(&self) -> usize {
        self.entries.lock().unwrap_or_else(|e| e.into_inner()).len()
    }
}

struct ActiveCancelGuard {
    cache: Arc<CompiledPackageCache>,
    token: u64,
}

impl Drop for ActiveCancelGuard {
    fn drop(&mut self) {
        self.cache.unregister_active(self.token);
    }
}

/// Parse a canonical tool target (`[org/]package/function[@release]`) into
/// `(package, entrypoint, release)`.
pub(crate) fn parse_tool_target(target: &str) -> Result<(String, String, Option<String>), String> {
    let trimmed = target.trim();
    if trimmed.is_empty() {
        return Err("call target must not be empty".into());
    }
    let parsed = api::target::Published::parse(trimmed).map_err(|e| e.into_message())?;
    let function = parsed.function.ok_or_else(|| {
        format!("call target {trimmed:?} must include a function (expected [org/]package/function)")
    })?;
    Ok((parsed.package, function, parsed.release))
}

fn parse_sha256_hex(raw: &str) -> Option<&str> {
    let hex = raw.trim().strip_prefix("sha256:")?;
    (hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit())).then_some(hex)
}

fn canonical_run_output_ref(child_id: &str, output: &str, index: u32) -> String {
    if index > 0 {
        format!("run:{child_id}/outputs/{output}?index={index}")
    } else {
        format!("run:{child_id}/outputs/{output}")
    }
}

#[derive(Clone, Debug)]
enum ParsedRef {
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

fn parse_artifact_ref(raw: &str) -> Result<Option<ParsedRef>, String> {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("run:") {
        let Some((child_id, after)) = rest.split_once("/outputs/") else {
            return Err(format!(
                "invalid run output ref {trimmed:?} (expected run:<id>/outputs/<name>)"
            ));
        };
        if child_id.is_empty() || child_id.contains(['/', '\\', '?']) || child_id.contains("..") {
            return Err(format!("invalid child run id in {trimmed:?}"));
        }
        let (output, index) = match after.split_once('?') {
            Some((name, query)) => {
                let mut idx = None;
                for pair in query.split('&') {
                    if let Some(val) = pair.strip_prefix("index=") {
                        let parsed: u32 = val.parse().map_err(|_| {
                            format!("invalid output index in {trimmed:?}: {val:?}")
                        })?;
                        if parsed == 0 {
                            return Err(format!("output index in {trimmed:?} must be >= 1"));
                        }
                        idx = Some(parsed);
                    }
                }
                (name, idx)
            }
            None => (after, None),
        };
        validate_output_name(output)?;
        return Ok(Some(ParsedRef::RunOutput {
            child_id: child_id.to_owned(),
            output: output.to_owned(),
            index,
        }));
    }
    if let Some(rest) = trimmed.strip_prefix("artifact:") {
        let hex = parse_sha256_hex(rest).ok_or_else(|| {
            format!("invalid artifact digest ref {trimmed:?} (expected artifact:sha256:<64-hex>)")
        })?;
        let lower = hex.to_ascii_lowercase();
        return Ok(Some(ParsedRef::ArtifactDigest {
            digest: format!("sha256:{lower}"),
            hex: lower,
        }));
    }
    if let Some(hex) = parse_sha256_hex(trimmed) {
        let lower = hex.to_ascii_lowercase();
        return Ok(Some(ParsedRef::ArtifactDigest {
            digest: format!("sha256:{lower}"),
            hex: lower,
        }));
    }
    if trimmed.starts_with("attempt:") {
        return Ok(Some(ParsedRef::AttemptRef(trimmed.to_owned())));
    }
    Ok(None)
}

#[derive(Clone)]
struct ChildOutputMeta {
    child_exec_id: String,
    child_request_id: String,
    output: String,
    index: Option<u32>,
    media_type: String,
    digest: String,
}

#[derive(Default)]
struct OutputIndex {
    /// `(child_request_id, output, index)` -> metadata
    by_output: HashMap<(String, String, Option<u32>), ChildOutputMeta>,
    /// `sha256:<hex>` -> media_type
    by_digest: HashMap<String, String>,
    /// `child_request_id` -> `child_exec_id`
    child_exec_ids: HashMap<String, String>,
}

struct ResolvedToolInput {
    digest: String,
    length: u64,
    media_type: String,
}

fn resolve_json_inputs(
    value: &mut Value,
    resolver: &dyn Fn(&ParsedRef) -> Result<ResolvedToolInput, String>,
) -> Result<Vec<InputFile>, String> {
    let mut collected: Vec<InputFile> = Vec::new();
    let mut seen_digests: HashMap<String, u32> = HashMap::new();
    let mut next_order = 0u32;

    fn walk(
        node: &mut Value,
        key_hint: Option<&str>,
        resolver: &dyn Fn(&ParsedRef) -> Result<ResolvedToolInput, String>,
        collected: &mut Vec<InputFile>,
        seen: &mut HashMap<String, u32>,
        next_order: &mut u32,
    ) -> Result<(), String> {
        match node {
            Value::String(s) => {
                if let Some(parsed) = parse_artifact_ref(s)? {
                    let resolved = resolver(&parsed)?;
                    if !seen.contains_key(&resolved.digest) {
                        let order = *next_order;
                        *next_order += 1;
                        seen.insert(resolved.digest.clone(), order);
                        collected.push(InputFile {
                            input_id: key_hint.unwrap_or("input").to_owned(),
                            digest: resolved.digest.clone(),
                            length: resolved.length,
                            media_type: resolved.media_type,
                            order,
                        });
                    }
                    *s = resolved.digest;
                }
            }
            Value::Array(items) => {
                for item in items {
                    walk(item, key_hint, resolver, collected, seen, next_order)?;
                }
            }
            Value::Object(map) => {
                for (k, v) in map.iter_mut() {
                    walk(v, Some(k.as_str()), resolver, collected, seen, next_order)?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    walk(
        value,
        None,
        resolver,
        &mut collected,
        &mut seen_digests,
        &mut next_order,
    )?;
    Ok(collected)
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

/// Extract the logical output name from a spool `attempt:<req>/<name>/<idx>` reference.
fn output_name_from_attempt_ref(asset_ref: &str) -> Option<&str> {
    let tail: Vec<_> = asset_ref.rsplitn(3, '/').collect();
    (tail.len() == 3 && !tail[1].is_empty()).then_some(tail[1])
}

/// Map `attempt:<req>/<name>/<idx>` to its spool filename `<name>-<idx>`.
fn spool_filename_for_attempt_ref(asset_ref: &str) -> Option<String> {
    let tail: Vec<_> = asset_ref.rsplitn(3, '/').collect();
    if tail.len() == 3 && !tail[1].is_empty() && !tail[0].is_empty() {
        Some(format!("{}-{}", tail[1], tail[0]))
    } else {
        None
    }
}

fn read_spool_file_bounded(
    spool: &Path,
    filename: &str,
    max_bytes: usize,
) -> Result<Vec<u8>, HostError> {
    if filename.is_empty()
        || filename.contains(['/', '\\'])
        || filename.starts_with('.')
        || filename.contains("..")
    {
        return Err(HostError::invalid_input(format!(
            "invalid spool filename {filename:?}"
        )));
    }
    let path = spool.join(filename);
    let meta = fs::symlink_metadata(&path)
        .map_err(|e| HostError::new("io_error", format!("spool file missing: {e}"), false))?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Err(HostError::invalid_input(
            "spool artifact must be a regular non-symlink file",
        ));
    }
    if meta.len() > max_bytes as u64 {
        return Err(HostError::new(
            "artifact_too_large",
            format!("spool artifact exceeds {max_bytes} byte limit"),
            false,
        ));
    }
    let mut opts = OpenOptions::new();
    opts.read(true);
    let mut file = platform::durable::open_nofollow(&path, &opts)
        .map_err(|e| HostError::new("io_error", format!("cannot open spool artifact: {e}"), false))?;
    let mut buf = Vec::with_capacity(meta.len() as usize);
    file.by_ref()
        .take((max_bytes as u64) + 1)
        .read_to_end(&mut buf)
        .map_err(|e| HostError::new("io_error", format!("cannot read spool artifact: {e}"), false))?;
    if buf.len() > max_bytes {
        return Err(HostError::new(
            "artifact_too_large",
            format!("spool artifact exceeds {max_bytes} byte limit"),
            false,
        ));
    }
    Ok(buf)
}

/// Sink streaming guest `progress`, `log`, and `report-preview` events directly onto the run's
/// Engine SSE event stream.
struct EngineEventSink {
    engine: Arc<Engine>,
    run_id: String,
    units: AtomicU64,
}

impl EventSink for EngineEventSink {
    fn on_event(&mut self, event: WasmHostEvent) {
        match event {
            WasmHostEvent::Progress {
                stage,
                fraction,
                detail,
            } => {
                let units = self.units.fetch_add(1, Ordering::Relaxed) + 1;
                let mut payload = json!({ "stage": stage });
                if let Some(frac) = fraction {
                    payload["stage_fraction"] = json!(frac);
                    payload["overall_fraction"] = json!(frac);
                }
                if let Some(detail) = detail {
                    if !detail.is_empty() {
                        payload["detail"] = json!(detail);
                    }
                }
                let _ = self
                    .engine
                    .observe_progress(&self.run_id, units, payload.to_string());
            }
            WasmHostEvent::Log { level, msg } => {
                let _ = self.engine.append_package_log(&self.run_id, level, &msg);
            }
            WasmHostEvent::Preview { mime, bytes } => {
                let frame = executor_api::PreviewFrame {
                    position: 0,
                    total: 0,
                    media_type: mime,
                    width: 0,
                    height: 0,
                    frames: 1,
                    data: bytes,
                };
                let _ = self.engine.observe_preview(&self.run_id, &frame);
            }
        }
    }
}

/// Shared state backing [`EnginePackageBackend`] across bounded parallel `call-batch` worker threads.
struct SharedBackendState {
    engine: Arc<Engine>,
    runs: Option<Arc<Runs>>,
    calls: Option<Arc<Calls>>,
    parent_record: Execution,
    parent_key: RunKey,
    actor: String,
    request_id: String,
    spool: PathBuf,
    cancel_signal: CancelSignal,
    timed_out: Arc<AtomicBool>,
    max_input_bytes: usize,
    step_seq: AtomicU32,
    active_children: Arc<Mutex<Vec<String>>>,
    output_index: Mutex<OutputIndex>,
    pin_leases: Mutex<HashMap<String, String>>,
    emitted_artifacts: Mutex<BTreeSet<String>>,
    /// Maps `attempt:<req>/<name>/<idx>` -> media_type for `write-output` files seen via `emit-output`.
    spool_media_types: Mutex<HashMap<String, String>>,
    boot_id: String,
    lease_nonce: String,
}

/// The memo entry of a call with a key: its target's and input's too, and apart from `memo-put`'s entries, whose keys hold no space.
fn call_memo(spec: &CallSpec) -> Option<String> {
    let key = spec
        .memo_key
        .as_deref()
        .map(str::trim)
        .filter(|k| !k.is_empty())?;
    let call = json!([key, spec.target.trim(), spec.input_json]).to_string();
    Some(format!("call {}", sha256::hex_digest(call.as_bytes())))
}

impl SharedBackendState {
    fn actor_lease_key(&self) -> String {
        crate::private_io::resource_key(&self.actor)
    }

    fn pin_active_object(&self, hex: &str, length: u64) {
        if !self.engine.is_zero_trace() {
            return;
        }
        if self
            .pin_leases
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(hex)
        {
            return;
        }
        let Some(runs) = &self.runs else {
            return;
        };
        let actor_key = self.actor_lease_key();
        let lease_id = format!(
            "wasm-pin:{}:{}:{}:{hex}",
            self.boot_id, self.parent_record.id, self.lease_nonce
        );
        let now = now_ms();
        let object = ObjectRef {
            sha256: hex.to_owned(),
            length,
        };
        let created = {
            let _custody = runs.objects.guard();
            self.engine
                .with_journal(|j| j.create_artifact_lease(&lease_id, &actor_key, &object, i64::MAX, now))
        };
        if created.is_ok() {
            self.pin_leases
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(hex.to_owned(), lease_id);
            crate::reclaim::wake_all();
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
        if !self.engine.is_zero_trace() {
            return;
        }
        let actor_key = self.actor_lease_key();
        let _ = self.engine.release_artifact_lease(&actor_key, &lease_id);
    }

    fn release_all_pin_leases(&self) {
        let ids: Vec<String> = self
            .pin_leases
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .drain()
            .map(|(_, id)| id)
            .collect();
        if !self.engine.is_zero_trace() || ids.is_empty() {
            return;
        }
        let actor_key = self.actor_lease_key();
        for lease_id in ids {
            let _ = self.engine.release_artifact_lease(&actor_key, &lease_id);
        }
    }

    fn cancel_active_children(&self) {
        let children: Vec<String> = self
            .active_children
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        for child_exec_id in children {
            let _ = self.engine.cancel(&child_exec_id, &self.actor);
        }
        if let Some(calls) = &self.calls {
            calls.stop_children(&self.parent_record.id);
        }
    }

    fn memo_get_inner(&self, key: &str) -> Result<Option<Vec<u8>>, HostError> {
        let Some(runs) = &self.runs else {
            return Ok(None);
        };
        let digest = runs
            .wasm_memo
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&self.actor, key);
        let Some(digest) = digest else {
            return Ok(None);
        };
        match runs.objects.read(&self.actor, &digest) {
            Ok(Some(bytes)) => Ok(Some(bytes)),
            Ok(None) => Ok(None),
            Err(err) => Err(HostError::new(
                "memo_read_failed",
                format!("failed to read memo object {digest}: {err}"),
                true,
            )),
        }
    }

    fn memo_put_inner(&self, key: &str, value: &[u8]) -> Result<(), HostError> {
        let Some(runs) = &self.runs else {
            return Ok(());
        };
        let hex = sha256::hex_digest(value);
        let digest = format!("sha256:{hex}");
        runs.objects
            .carried(&self.actor, &digest, value)
            .map_err(|e| {
                HostError::new(
                    "memo_store_failed",
                    format!("failed to store memo object: {e:?}"),
                    true,
                )
            })?;
        self.pin_active_object(&hex, value.len() as u64);
        runs.wasm_memo
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .put(&self.actor, key, digest);
        Ok(())
    }

    fn record_child_outputs(
        &self,
        child_exec_id: &str,
        child_request_id: &str,
        outputs: &[v1::Product],
    ) {
        let mut index = self.output_index.lock().unwrap_or_else(|e| e.into_inner());
        index
            .child_exec_ids
            .insert(child_request_id.to_owned(), child_exec_id.to_owned());
        for p in outputs {
            if p.checkpoint.is_some() || p.digest.is_empty() {
                continue;
            }
            let idx_opt = (p.index > 0).then_some(p.index);
            let meta = ChildOutputMeta {
                child_exec_id: child_exec_id.to_owned(),
                child_request_id: child_request_id.to_owned(),
                output: p.output.clone(),
                index: idx_opt,
                media_type: p.media_type.clone(),
                digest: p.digest.clone(),
            };
            index
                .by_output
                .insert((child_request_id.to_owned(), p.output.clone(), idx_opt), meta);
            if !p.media_type.is_empty() {
                index
                    .by_digest
                    .entry(p.digest.clone())
                    .or_insert_with(|| p.media_type.clone());
            }
        }
    }

    fn resolve_tool_input(&self, parsed: &ParsedRef) -> Result<ResolvedToolInput, String> {
        let runs = self
            .runs
            .as_ref()
            .ok_or_else(|| "engine runs unavailable".to_owned())?;
        match parsed {
            ParsedRef::RunOutput {
                child_id,
                output,
                index,
            } => {
                let child_exec_id = self
                    .output_index
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .child_exec_ids
                    .get(child_id)
                    .cloned()
                    .ok_or_else(|| {
                        format!(
                            "call input references run {child_id:?}, which does not belong to this run"
                        )
                    })?;
                let snap = runs
                    .open_output_for_actor(&self.actor, &child_exec_id, output, *index)
                    .map_err(|e| format!("child output {child_id}/{output} failed: {}", e.message))?;
                let digest = snap
                    .sha256
                    .ok_or_else(|| format!("child output {child_id}/{output} has not finalized"))?;
                Ok(ResolvedToolInput {
                    digest,
                    length: snap.length,
                    media_type: if snap.media_type.is_empty() {
                        "application/octet-stream".into()
                    } else {
                        snap.media_type
                    },
                })
            }
            ParsedRef::ArtifactDigest { hex, digest } => {
                let hint = self
                    .output_index
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .by_digest
                    .get(digest)
                    .cloned();
                let snap = runs
                    .open_object_snapshot(&self.actor, hex, hint.as_deref())
                    .map_err(|e| {
                        format!("input artifact:{digest} is not accessible: {}", e.message)
                    })?;
                Ok(ResolvedToolInput {
                    digest: digest.clone(),
                    length: snap.length,
                    media_type: snap.media_type,
                })
            }
            ParsedRef::AttemptRef(attempt_ref) => {
                let filename = spool_filename_for_attempt_ref(attempt_ref).ok_or_else(|| {
                    format!("unrecognized spool artifact ref {attempt_ref:?}")
                })?;
                let bytes = read_spool_file_bounded(&self.spool, &filename, self.max_input_bytes)
                    .map_err(|e| e.message)?;
                let hex = sha256::hex_digest(&bytes);
                let digest = format!("sha256:{hex}");
                runs.objects
                    .carried(&self.actor, &digest, &bytes)
                    .map_err(|e| format!("failed to adopt spool input: {e:?}"))?;
                self.pin_active_object(&hex, bytes.len() as u64);
                let media_type = self
                    .spool_media_types
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(attempt_ref)
                    .cloned()
                    .unwrap_or_else(|| "application/octet-stream".into());
                Ok(ResolvedToolInput {
                    digest,
                    length: bytes.len() as u64,
                    media_type,
                })
            }
        }
    }

    fn call_single(&self, spec: CallSpec) -> Result<CallOutput, HostError> {
        if self.cancel_signal.is_cancelled() {
            return Err(HostError::cancelled());
        }
        if self.timed_out.load(Ordering::Acquire) {
            return Err(HostError::timed_out());
        }

        // Optional call-level memoization keyed by `(spec.memo_key, target, input_json)`.
        let memo = call_memo(&spec);
        if let Some(ref key) = memo {
            if let Some(cached_bytes) = self.memo_get_inner(key)? {
                if let Ok(cached) = serde_json::from_slice::<Value>(&cached_bytes) {
                    if let Some(result_json) = cached.get("result_json").and_then(Value::as_str) {
                        if let (Some(req_id), Some(exec_id)) = (
                            cached.get("child_request_id").and_then(Value::as_str),
                            cached.get("child_exec_id").and_then(Value::as_str),
                        ) {
                            self.output_index
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .child_exec_ids
                                .insert(req_id.to_owned(), exec_id.to_owned());
                        }
                        if let Ok(result_val) = serde_json::from_str::<Value>(result_json) {
                            if let Some(outputs) =
                                result_val.get("outputs").and_then(Value::as_array)
                            {
                                for item in outputs {
                                    if let (Some(digest), Some(length)) = (
                                        item.get("digest").and_then(Value::as_str),
                                        item.get("length").and_then(Value::as_u64),
                                    ) {
                                        if let Some(hex) = parse_sha256_hex(digest) {
                                            self.pin_active_object(hex, length);
                                        }
                                    }
                                }
                            }
                        }
                        let artifacts = cached
                            .get("artifacts")
                            .and_then(Value::as_array)
                            .map(|arr| {
                                arr.iter()
                                    .filter_map(|v| {
                                        Some(ArtifactDescriptor {
                                            id: v.get("id")?.as_str()?.to_owned(),
                                            media_type: v
                                                .get("media_type")
                                                .and_then(Value::as_str)
                                                .unwrap_or("application/octet-stream")
                                                .to_owned(),
                                        })
                                    })
                                    .collect()
                            })
                            .unwrap_or_default();
                        return Ok(CallOutput {
                            result_json: result_json.to_owned(),
                            artifacts,
                        });
                    }
                }
            }
        }

        let runs = self.runs.as_ref().ok_or_else(|| {
            HostError::new(
                "builtin_unavailable",
                format!("call({:?}) requires an attached Engine Runs dispatcher", spec.target),
                false,
            )
        })?;
        let (package, entrypoint, release) =
            parse_tool_target(&spec.target).map_err(HostError::invalid_input)?;
        let (input_val, resolved_inputs) = if spec.input_json.trim().is_empty() {
            (json!({}), Vec::new())
        } else {
            let mut val: Value = serde_json::from_str(&spec.input_json).map_err(|e| {
                HostError::invalid_input(format!("call input is not valid JSON: {e}"))
            })?;
            let resolved = resolve_json_inputs(&mut val, &|parsed| self.resolve_tool_input(parsed))
                .map_err(HostError::invalid_input)?;
            (val, resolved)
        };
        for inp in &resolved_inputs {
            if let Some(hex) = parse_sha256_hex(&inp.digest) {
                self.pin_active_object(hex, inp.length);
            }
        }

        let step = self.step_seq.fetch_add(1, Ordering::Relaxed);
        let child_request_id = format!(
            "{}/wasm-{step}-{}",
            self.request_id,
            &crate::uuid::simple()[..8]
        );
        let intent = format!(
            "sha256:{}",
            sha256::hex_digest(
                json!({
                    "parent": self.parent_record.id,
                    "step": step,
                    "target": spec.target,
                    "input": input_val,
                })
                .to_string()
                .as_bytes()
            )
        );

        struct WaitGuard<'a> {
            calls: Option<&'a Arc<Calls>>,
            key: RunKey,
        }
        impl Drop for WaitGuard<'_> {
            fn drop(&mut self) {
                if let Some(calls) = self.calls {
                    calls.end_in_process_wait(&self.key);
                }
            }
        }
        if let Some(calls) = &self.calls {
            calls.begin_in_process_wait(self.parent_key.clone());
        }
        let _wait_guard = WaitGuard {
            calls: self.calls.as_ref(),
            key: self.parent_key.clone(),
        };

        let child_exec = runs
            .child_package_call(
                &self.parent_record,
                &child_request_id,
                &intent,
                &package,
                release.as_deref(),
                &entrypoint,
                input_val,
                resolved_inputs,
            )
            .map_err(|refusal| {
                HostError::new(
                    refusal.code,
                    format!("call({:?}) refused: {}", spec.target, refusal.message),
                    false,
                )
            })?;
        let child_exec_id = child_exec.id.clone();

        {
            let mut active = self
                .active_children
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            active.push(child_exec_id.clone());
        }
        if self.cancel_signal.is_cancelled() {
            let _ = self.engine.cancel(&child_exec_id, &self.actor);
            return Err(HostError::cancelled());
        }
        if self.timed_out.load(Ordering::Acquire) {
            let _ = self.engine.cancel(&child_exec_id, &self.actor);
            return Err(HostError::timed_out());
        }

        // Wait for child settlement via Engine's observation epoch (zero busy spinning).
        let terminal_record = loop {
            if self.cancel_signal.is_cancelled() {
                let _ = self.engine.cancel(&child_exec_id, &self.actor);
                return Err(HostError::cancelled());
            }
            if self.timed_out.load(Ordering::Acquire) {
                let _ = self.engine.cancel(&child_exec_id, &self.actor);
                return Err(HostError::timed_out());
            }
            let epoch = self.engine.observed_epoch();
            let rec = self.engine.get(&child_exec_id).map_err(|e| {
                HostError::new("child_read_failed", format!("child run unreadable: {e}"), true)
            })?;
            if rec.state.terminal() {
                break rec;
            }
            let _ = self
                .engine
                .wait_observed(epoch, Some(Duration::from_millis(25)));
        };

        {
            let mut active = self
                .active_children
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            active.retain(|id| id != &child_exec_id);
        }

        match terminal_record.state {
            State::Completed => {
                let outcome = runs.child_outcome(&child_exec_id).map_err(|e| {
                    HostError::new(e.code.clone(), format!("child outcome failed: {}", e.message), false)
                })?;
                let result_val = outcome
                    .result
                    .as_ref()
                    .and_then(|raw| serde_json::from_str::<Value>(raw.get()).ok())
                    .unwrap_or_else(|| json!({}));
                self.record_child_outputs(&child_exec_id, &child_request_id, &outcome.outputs);
                let mut artifacts = Vec::new();
                for p in &outcome.outputs {
                    if p.checkpoint.is_none() {
                        if let Some(hex) = parse_sha256_hex(&p.digest) {
                            self.pin_active_object(hex, p.length);
                        }
                        artifacts.push(ArtifactDescriptor {
                            id: canonical_run_output_ref(&child_request_id, &p.output, p.index),
                            media_type: if p.media_type.is_empty() {
                                "application/octet-stream".to_owned()
                            } else {
                                p.media_type.clone()
                            },
                        });
                    }
                }
                let outputs: Vec<Value> = outcome
                    .outputs
                    .iter()
                    .map(|p| {
                        json!({
                            "output": p.output,
                            "index": p.index,
                            "digest": p.digest,
                            "media_type": p.media_type,
                            "length": p.length,
                            "asset_ref": canonical_run_output_ref(&child_request_id, &p.output, p.index),
                        })
                    })
                    .collect();
                let response = json!({
                    "run_id": child_request_id,
                    "status": outcome.status,
                    "result": result_val,
                    "outputs": outputs,
                });
                let output = CallOutput {
                    result_json: response.to_string(),
                    artifacts,
                };
                if let Some(ref key) = memo {
                    let memo_doc = json!({
                        "result_json": output.result_json,
                        "child_request_id": child_request_id,
                        "child_exec_id": child_exec_id,
                        "artifacts": output.artifacts.iter().map(|a| json!({
                            "id": a.id,
                            "media_type": a.media_type,
                        })).collect::<Vec<_>>(),
                    });
                    let _ = self.memo_put_inner(key, memo_doc.to_string().as_bytes());
                }
                Ok(output)
            }
            State::Canceled => Err(HostError::new(
                "cancelled",
                format!("child run {child_request_id} was canceled"),
                false,
            )),
            _ => {
                let failure = terminal_record
                    .failure
                    .as_deref()
                    .and_then(|raw| Failure::decode(raw).ok());
                let (code, message) = match failure {
                    Some(f) if !f.code.is_empty() => (f.code, f.message),
                    Some(f) => ("child_run_failed".into(), f.message),
                    None => (
                        "child_run_failed".into(),
                        format!("child run {child_request_id} failed"),
                    ),
                };
                Err(HostError::new(code, message, false))
            }
        }
    }

    fn read_artifact_bytes_and_mime(
        &self,
        artifact_id: &str,
        max_bytes: usize,
    ) -> Result<(Vec<u8>, String), HostError> {
        let parsed = parse_artifact_ref(artifact_id)
            .map_err(HostError::invalid_input)?
            .ok_or_else(|| {
                HostError::invalid_input(format!("unrecognized artifact ref {artifact_id:?}"))
            })?;
        match parsed {
            ParsedRef::AttemptRef(attempt_ref) => {
                let filename = spool_filename_for_attempt_ref(&attempt_ref).ok_or_else(|| {
                    HostError::invalid_input(format!("invalid spool ref {attempt_ref:?}"))
                })?;
                let bytes = read_spool_file_bounded(&self.spool, &filename, max_bytes)?;
                let mime = self
                    .spool_media_types
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(&attempt_ref)
                    .cloned()
                    .unwrap_or_else(|| sniff_media_type(&bytes).to_owned());
                Ok((bytes, mime))
            }
            ParsedRef::RunOutput {
                child_id,
                output,
                index,
            } => {
                let runs = self
                    .runs
                    .as_ref()
                    .ok_or_else(|| HostError::internal("engine runs unavailable"))?;
                let child_exec_id = self
                    .output_index
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .child_exec_ids
                    .get(&child_id)
                    .cloned()
                    .ok_or_else(|| {
                        HostError::new(
                            "unauthorized_artifact",
                            format!("artifact {artifact_id:?} does not belong to this run"),
                            false,
                        )
                    })?;
                let snap = runs
                    .open_output_for_actor(&self.actor, &child_exec_id, &output, index)
                    .map_err(|e| HostError::new(e.code.clone(), e.message.clone(), false))?;
                let mime = if snap.media_type.is_empty() {
                    "application/octet-stream".to_owned()
                } else {
                    snap.media_type.clone()
                };
                let bytes = read_output_snapshot_bounded(snap, max_bytes)?;
                Ok((bytes, mime))
            }
            ParsedRef::ArtifactDigest { hex, digest } => {
                let runs = self
                    .runs
                    .as_ref()
                    .ok_or_else(|| HostError::internal("engine runs unavailable"))?;
                let hint = self
                    .output_index
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .by_digest
                    .get(&digest)
                    .cloned();
                let snap = runs
                    .open_object_snapshot(&self.actor, &hex, hint.as_deref())
                    .map_err(|e| HostError::new(e.code.clone(), e.message.clone(), false))?;
                let mime = if snap.media_type.is_empty() {
                    "application/octet-stream".to_owned()
                } else {
                    snap.media_type.clone()
                };
                let bytes = read_output_snapshot_bounded(snap, max_bytes)?;
                Ok((bytes, mime))
            }
        }
    }
}

fn sniff_media_type(bytes: &[u8]) -> &'static str {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        "image/png"
    } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        "image/jpeg"
    } else if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        "image/webp"
    } else if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        "audio/wav"
    } else {
        "application/octet-stream"
    }
}

struct EnginePackageBackend {
    shared: Arc<SharedBackendState>,
}

impl PackageHostBackend for EnginePackageBackend {
    fn call(&mut self, spec: CallSpec) -> Result<CallOutput, HostError> {
        self.shared.call_single(spec)
    }

    fn call_batch(
        &mut self,
        specs: Vec<CallSpec>,
        max_concurrency: usize,
    ) -> Result<Vec<Result<CallOutput, HostError>>, HostError> {
        if specs.is_empty() {
            return Ok(Vec::new());
        }
        let workers = max_concurrency.max(1).min(specs.len());
        if workers == 1 {
            return Ok(specs
                .into_iter()
                .map(|spec| self.shared.call_single(spec))
                .collect());
        }
        let total = specs.len();
        let queue = Mutex::new(specs.into_iter().enumerate().collect::<VecDeque<_>>());
        let results: Mutex<Vec<Option<Result<CallOutput, HostError>>>> =
            Mutex::new((0..total).map(|_| None).collect());
        let vault_scope = crate::sealed_vault::current_scope();
        let private_scope = crate::private_io::current();

        std::thread::scope(|scope| {
            for _ in 0..workers {
                let shared = Arc::clone(&self.shared);
                let queue_ref = &queue;
                let results_ref = &results;
                let vault_scope = vault_scope.clone();
                let private_scope = private_scope.clone();
                scope.spawn(move || {
                    crate::sealed_vault::within_scope_opt(vault_scope.as_deref(), || {
                        crate::private_io::within(private_scope, || loop {
                            let next = queue_ref
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .pop_front();
                            let Some((idx, spec)) = next else {
                                break;
                            };
                            let res = shared.call_single(spec);
                            results_ref.lock().unwrap_or_else(|e| e.into_inner())[idx] = Some(res);
                        })
                    })
                });
            }
        });

        Ok(results
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
            .into_iter()
            .map(|slot| slot.unwrap_or_else(|| Err(HostError::internal("missing batch slot"))))
            .collect())
    }

    fn memo_get(&mut self, key: &str) -> Result<Option<Vec<u8>>, HostError> {
        self.shared.memo_get_inner(key)
    }

    fn memo_put(&mut self, key: &str, value: &[u8]) -> Result<(), HostError> {
        self.shared.memo_put_inner(key, value)
    }

    fn get_input(&mut self, name: &str) -> Option<ArtifactDescriptor> {
        // 1. Check declared RunSpec file inputs (`record.invocation.inputs`).
        if let Some(inp) = self
            .shared
            .parent_record
            .invocation
            .inputs
            .iter()
            .find(|f| f.input_id == name)
        {
            let id = if inp.digest.starts_with("artifact:") {
                inp.digest.clone()
            } else {
                format!("artifact:{}", inp.digest)
            };
            return Some(ArtifactDescriptor {
                id,
                media_type: if inp.media_type.is_empty() {
                    "application/octet-stream".to_owned()
                } else {
                    inp.media_type.clone()
                },
            });
        }
        // 2. Check string artifact refs in `record.invocation.input[name]`.
        let raw = self
            .shared
            .parent_record
            .invocation
            .input
            .get(name)
            .and_then(|v| {
                v.as_str()
                    .or_else(|| v.get("asset_ref").and_then(Value::as_str))
            })?;
        if let Ok(Some(ParsedRef::ArtifactDigest { hex, digest })) = parse_artifact_ref(raw) {
            let media_type = self
                .shared
                .runs
                .as_ref()
                .and_then(|runs| runs.open_object_snapshot(&self.shared.actor, &hex, None).ok())
                .map(|snap| snap.media_type)
                .filter(|mt| !mt.is_empty())
                .unwrap_or_else(|| "application/octet-stream".to_owned());
            return Some(ArtifactDescriptor {
                id: format!("artifact:{digest}"),
                media_type,
            });
        }
        None
    }

    fn read_artifact_bytes(
        &mut self,
        artifact_id: &str,
        max_bytes: usize,
    ) -> Result<Vec<u8>, HostError> {
        let (bytes, _) = self
            .shared
            .read_artifact_bytes_and_mime(artifact_id, max_bytes)?;
        Ok(bytes)
    }

    fn emit_output(&mut self, name: &str, artifact_id: &str) -> Result<String, HostError> {
        validate_output_name(name).map_err(HostError::invalid_input)?;
        let (bytes, media_type) = self
            .shared
            .read_artifact_bytes_and_mime(artifact_id, self.shared.max_input_bytes)?;
        let (object, _) = crate::products::publish_bytes(
            &self.shared.engine,
            &self.shared.actor,
            &self.shared.parent_record.id,
            &self.shared.request_id,
            name,
            &media_type,
            &bytes,
        )
        .map_err(|e| {
            HostError::new(
                "output_publish_failed",
                format!("failed to publish output {name:?}: {e}"),
                false,
            )
        })?;
        self.shared
            .emitted_artifacts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(artifact_id.to_owned());
        Ok(format!("artifact:sha256:{}", object.sha256))
    }

    fn on_artifact_dropped(&mut self, artifact_id: &str, was_emitted: bool) {
        if was_emitted {
            return;
        }
        let Ok(Some(parsed)) = parse_artifact_ref(artifact_id) else {
            return;
        };
        match parsed {
            ParsedRef::ArtifactDigest { hex, .. } => {
                self.shared.release_single_pin_lease(&hex);
            }
            ParsedRef::RunOutput {
                child_id,
                output,
                index,
            } => {
                let digest = self
                    .shared
                    .output_index
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .by_output
                    .get(&(child_id, output, index))
                    .map(|m| m.digest.clone());
                if let Some(hex) = digest.as_deref().and_then(parse_sha256_hex) {
                    self.shared.release_single_pin_lease(hex);
                }
            }
            ParsedRef::AttemptRef(_) => {}
        }
    }

    fn discover(&mut self, query_json: &str) -> Result<String, HostError> {
        let base_str = default_discover(query_json)?;
        let mut doc: Value = serde_json::from_str(&base_str).unwrap_or_else(|_| json!({}));
        let filter = if query_json.trim().is_empty() {
            None
        } else {
            serde_json::from_str::<Value>(query_json)
                .ok()
                .and_then(|q| {
                    q.get("query")
                        .or_else(|| q.get("q"))
                        .and_then(Value::as_str)
                        .map(str::to_ascii_lowercase)
                })
        };
        if let Ok(installed) = self.shared.engine.installations(&self.shared.actor) {
            let pkgs: Vec<Value> = installed
                .into_iter()
                .filter(|inst| {
                    filter
                        .as_deref()
                        .is_none_or(|q| inst.package.to_ascii_lowercase().contains(q))
                })
                .map(|inst| {
                    json!({
                        "package": inst.package,
                        "release": inst.release,
                    })
                })
                .collect();
            if let Some(obj) = doc.as_object_mut() {
                obj.insert("packages".into(), Value::Array(pkgs));
            }
        }
        Ok(doc.to_string())
    }

    fn guide(&mut self, model: &str) -> Result<String, HostError> {
        default_guide(model)
    }
}

/// Execute a weightless `cozy:package@0.3.0` `.wasm` run in-process inside Engine on the unified
/// `Runs` table with zero GPU lease (`degree == 0`).
pub(crate) fn execute_in_process(
    pool: &Arc<Pool>,
    engine: &Arc<Engine>,
    id: &str,
    held: HeldGeneration,
    wasm_path: &Path,
    wasm_sha256: &str,
    calls: Option<&Arc<Calls>>,
) -> io::Result<()> {
    let record = engine.get(id)?;
    if record.cancel_actor.is_some() {
        engine.finish(id, Outcome::Canceled)?;
        return Ok(());
    }
    let _retention = held.retention();

    let executor_facts = crate::journal::ExecutorFacts::observed(
        std::process::id(),
        format!("cozy-engine-wasm/{}", env!("CARGO_PKG_VERSION")),
        tensorfs::VERSION.to_owned(),
    );
    if !engine.authorize_managed(id, Some(executor_facts))? {
        engine.finish(id, Outcome::Canceled)?;
        return Ok(());
    }
    // Initialize progress with a JSON object so `report-preview` can attach `preview` numbers cleanly.
    let _ = engine.observe_progress(id, 0, json!({"stage": "starting"}).to_string());

    let sandbox = WasmSandboxConfig::default();
    let max_output_bytes = sandbox.max_output_bytes;
    let max_input_bytes = sandbox.max_input_bytes;
    let (package, _cache_hit) =
        match pool
            .wasm_packages()
            .get_or_compile(wasm_path, wasm_sha256, sandbox)
        {
            Ok(compiled) => compiled,
            Err(err) => {
                engine.finish(
                    id,
                    Outcome::Failed(Failure {
                        status: 2,
                        cause: 1,
                        origin: 2,
                        code: err.code().to_owned(),
                        message: err.to_string(),
                    }),
                )?;
                return Ok(());
            }
        };

    let spool = Spool(engine.staging(id)?);
    let submission = record.submission.as_ref();
    let actor = submission
        .map(|s| s.actor.clone())
        .unwrap_or_default();
    let request_id = submission
        .map(|s| s.request_id.clone())
        .unwrap_or_else(|| id.to_owned());

    let cancel_signal = CancelSignal::new();
    let timed_out = Arc::new(AtomicBool::new(false));
    let active_children = Arc::new(Mutex::new(Vec::<String>::new()));

    let cancel_token = pool.wasm_packages().register_active(cancel_signal.clone());
    let _active_guard = ActiveCancelGuard {
        cache: Arc::clone(pool.wasm_packages()),
        token: cancel_token,
    };

    let shared = Arc::new(SharedBackendState {
        engine: Arc::clone(engine),
        runs: calls.and_then(|c| c.runs()),
        calls: calls.cloned(),
        parent_record: record.clone(),
        parent_key: engine.run_key(id),
        actor: actor.clone(),
        request_id: request_id.clone(),
        spool: spool.0.clone(),
        cancel_signal: cancel_signal.clone(),
        timed_out: Arc::clone(&timed_out),
        max_input_bytes,
        step_seq: AtomicU32::new(0),
        active_children: Arc::clone(&active_children),
        output_index: Mutex::new(OutputIndex::default()),
        pin_leases: Mutex::new(HashMap::new()),
        emitted_artifacts: Mutex::new(BTreeSet::new()),
        spool_media_types: Mutex::new(HashMap::new()),
        boot_id: record.acceptance_boot_id.clone(),
        lease_nonce: crate::uuid::simple()[..8].to_owned(),
    });

    // Propagate run cancellation immediately to both Wasmtime epoch watchdog and active child runs.
    let run_stop = engine.run_stop(id);
    let shared_for_cancel = Arc::clone(&shared);
    let _on_cancel = run_stop.on_cancel(move || {
        shared_for_cancel.cancel_signal.cancel();
        shared_for_cancel.cancel_active_children();
    });
    if run_stop.is_cancelled() || engine.get(id)?.cancel_actor.is_some() {
        shared.cancel_signal.cancel();
        shared.cancel_active_children();
        engine.finish(id, Outcome::Canceled)?;
        return Ok(());
    }

    let request_json = serde_json::to_string(&record.invocation.input)
        .unwrap_or_else(|_| "{}".to_owned());
    let entrypoint = if record.invocation.entrypoint.is_empty() {
        "run".to_owned()
    } else {
        record.invocation.entrypoint.clone()
    };

    let shared_for_timeout = Arc::clone(&shared);
    let ctx = PackageInvokeContext {
        request_id: request_id.clone(),
        entrypoint,
        request_json,
        spool: spool.0.clone(),
        max_output_bytes,
        allowed_inputs: StagedInputs::default(),
        cancel: cancel_signal,
        timed_out,
        deadline: None,
        previews_enabled: true,
        on_timeout: Some(Box::new(move || {
            shared_for_timeout.cancel_active_children();
        })),
    };
    let sink = Box::new(EngineEventSink {
        engine: Arc::clone(engine),
        run_id: id.to_owned(),
        units: AtomicU64::new(0),
    });
    let backend = Box::new(EnginePackageBackend {
        shared: Arc::clone(&shared),
    });

    let exec_res = package.invoke(ctx, sink, backend);

    // Always release intermediate pin leases and cancel any dangling child runs before exiting.
    shared.release_all_pin_leases();

    if engine.get(id)?.cancel_actor.is_some() {
        shared.cancel_active_children();
        engine.finish(id, Outcome::Canceled)?;
        return Ok(());
    }

    match exec_res {
        Ok(res) => {
            if res.response_json.len() > MAX_RESULT_JSON_BYTES {
                engine.finish(
                    id,
                    Outcome::Failed(Failure {
                        status: 2,
                        cause: 1,
                        origin: 1,
                        code: "wasm_output_limit_exceeded".into(),
                        message: format!(
                            "wasm response JSON exceeds {MAX_RESULT_JSON_BYTES} byte limit ({} bytes)",
                            res.response_json.len()
                        ),
                    }),
                )?;
                return Ok(());
            }
            let value: Value = match serde_json::from_str::<Value>(&res.response_json) {
                Ok(Value::Object(map)) => Value::Object(map),
                Ok(other) => json!({ "result": other }),
                Err(_) => json!({ "text": res.response_json }),
            };

            // Publish every `write-output` artifact not already published by an explicit `emit-output`.
            let emitted = shared
                .emitted_artifacts
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            let mut bindings: Vec<AssetBinding> = Vec::new();
            for output in &res.outputs {
                if let Some(filename) = spool_filename_for_attempt_ref(&output.asset_ref) {
                    if let Ok(bytes) =
                        read_spool_file_bounded(&spool.0, &filename, max_input_bytes)
                    {
                        if !emitted.contains(&output.asset_ref) {
                            let out_name = output_name_from_attempt_ref(&output.asset_ref)
                                .unwrap_or("output");
                            if let Err(err) = crate::products::publish_bytes(
                                engine,
                                &actor,
                                id,
                                &request_id,
                                out_name,
                                &output.media_type,
                                &bytes,
                            ) {
                                engine.finish(
                                    id,
                                    Outcome::Failed(Failure::custody(&format!(
                                        "failed to publish wasm output {out_name:?}: {err}"
                                    ))),
                                )?;
                                return Ok(());
                            }
                        }
                        if res.response_json.contains(&output.asset_ref) {
                            bindings.push(AssetBinding {
                                relative_path: filename,
                                asset_ref: output.asset_ref.clone(),
                                media_type: output.media_type.clone(),
                                length: bytes.len() as u64,
                            });
                        }
                    }
                }
            }

            let outcome = if engine.get(id)?.cancel_actor.is_some() {
                Outcome::Canceled
            } else {
                match engine.managed_result_record(id, &spool.0, value, bindings, Vec::new()) {
                    Ok(result_record) => Outcome::Completed(result_record),
                    Err(err) => Outcome::Failed(Failure::custody(&err.to_string())),
                }
            };
            engine.finish(id, outcome)?;
            Ok(())
        }
        Err(WasmError::Cancelled) => {
            shared.cancel_active_children();
            engine.finish(id, Outcome::Canceled)?;
            Ok(())
        }
        Err(err) => {
            shared.cancel_active_children();
            let origin = match err {
                WasmError::GuestError { .. }
                | WasmError::FuelExhausted
                | WasmError::TimedOut
                | WasmError::MemoryLimitExceeded(_)
                | WasmError::OutputLimitExceeded(_)
                | WasmError::Trap(_) => 1,
                _ => 2,
            };
            engine.finish(
                id,
                Outcome::Failed(Failure {
                    status: 2,
                    cause: 1,
                    origin,
                    code: err.code().to_owned(),
                    message: err.to_string(),
                }),
            )?;
            Ok(())
        }
    }
}

#[cfg(all(test, feature = "wasm"))]
mod tests {
    use super::*;
    use crate::api::auth::VerifiedActor;
    use crate::gpu_service::GpuConfig;
    use crate::origin::Machine;
    use crate::published::Publisher;
    use crate::runs::{Log as RunLog, Runs};
    use crate::service::Service;
    use std::io::Read as _;

    fn build_in_process_demo_wasm() -> Vec<u8> {
        wat::parse_str(
            r#"
(component
  (import "cozy:package/host@0.3.0" (instance $host
    (type $err_t (record (field "code" string) (field "message" string) (field "retryable" bool)))
    (export "error" (type $err (eq $err_t)))
    (type $lvl_t (enum "debug" "info" "warn" "error"))
    (export "log-level" (type $lvl (eq $lvl_t)))
    (export "artifact" (type $art (sub resource)))
    (export "memo-get" (func (param "key" string) (result (result (option (list u8)) (error $err)))))
    (export "memo-put" (func (param "key" string) (param "value" (list u8)) (result (result (error $err)))))
    (export "write-output" (func (param "name" string) (param "mime" string) (param "bytes" (list u8)) (result (result (own $art) (error $err)))))
    (export "emit-output" (func (param "name" string) (param "art" (borrow $art)) (result (result (error $err)))))
    (export "progress" (func (param "stage" string) (param "fraction" (option f32)) (param "detail" (option string))))
    (export "log" (func (param "level" $lvl) (param "msg" string)))
    (export "report-preview" (func (param "mime" string) (param "bytes" (list u8)) (result (result (error $err)))))
    (export "discover" (func (param "query-json" string) (result (result string (error $err)))))
    (export "guide" (func (param "model" string) (result (result string (error $err)))))
  ))
  (alias export $host "error" (type $herr))
  (alias export $host "artifact" (type $hart))

  (core module $mem_mod
    (memory (export "memory") 2)
    (global $bump (mut i32) (i32.const 8192))
    (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32)
      (local $ptr i32)
      (local.set $ptr (global.get $bump))
      (global.set $bump (i32.add (local.get $ptr) (i32.and (i32.add (local.get 3) (i32.const 7)) (i32.const -8))))
      (local.get $ptr)
    )
  )
  (core instance $mem_inst (instantiate $mem_mod))
  (alias core export $mem_inst "memory" (core memory $mem))
  (alias core export $mem_inst "cabi_realloc" (core func $realloc))

  (alias export $host "memo-get" (func $f_mget))
  (alias export $host "memo-put" (func $f_mput))
  (alias export $host "write-output" (func $f_write))
  (alias export $host "emit-output" (func $f_emit))
  (alias export $host "progress" (func $f_prog))
  (alias export $host "log" (func $f_log))
  (alias export $host "report-preview" (func $f_prev))
  (alias export $host "discover" (func $f_disc))
  (alias export $host "guide" (func $f_guide))

  (core func $c_mget (canon lower (func $f_mget) (memory $mem) (realloc $realloc)))
  (core func $c_mput (canon lower (func $f_mput) (memory $mem) (realloc $realloc)))
  (core func $c_write (canon lower (func $f_write) (memory $mem) (realloc $realloc)))
  (core func $c_emit (canon lower (func $f_emit) (memory $mem) (realloc $realloc)))
  (core func $c_prog (canon lower (func $f_prog) (memory $mem)))
  (core func $c_log (canon lower (func $f_log) (memory $mem)))
  (core func $c_prev (canon lower (func $f_prev) (memory $mem) (realloc $realloc)))
  (core func $c_disc (canon lower (func $f_disc) (memory $mem) (realloc $realloc)))
  (core func $c_guide (canon lower (func $f_guide) (memory $mem) (realloc $realloc)))
  (core func $c_art_drop (canon resource.drop $hart))

  (core instance $hc
    (export "memo-get" (func $c_mget))
    (export "memo-put" (func $c_mput))
    (export "write-output" (func $c_write))
    (export "emit-output" (func $c_emit))
    (export "progress" (func $c_prog))
    (export "log" (func $c_log))
    (export "report-preview" (func $c_prev))
    (export "discover" (func $c_disc))
    (export "guide" (func $c_guide))
    (export "art-drop" (func $c_art_drop))
  )

  (core module $core
    (import "mem" "memory" (memory 2))
    (import "h" "memo-get" (func $mget (param i32 i32 i32)))
    (import "h" "memo-put" (func $mput (param i32 i32 i32 i32 i32)))
    (import "h" "write-output" (func $write (param i32 i32 i32 i32 i32 i32 i32)))
    (import "h" "emit-output" (func $emit (param i32 i32 i32 i32)))
    (import "h" "progress" (func $prog (param i32 i32 i32 f32 i32 i32 i32)))
    (import "h" "log" (func $log (param i32 i32 i32)))
    (import "h" "report-preview" (func $prev (param i32 i32 i32 i32 i32)))
    (import "h" "discover" (func $disc (param i32 i32 i32)))
    (import "h" "guide" (func $guide (param i32 i32 i32)))
    (import "h" "art-drop" (func $drop (param i32)))

    (data (i32.const 100) "render")
    (data (i32.const 120) "hello from engine wasm")
    (data (i32.const 160) "memo-k1")
    (data (i32.const 180) "memo-val")
    (data (i32.const 200) "hero")
    (data (i32.const 220) "image/png")
    (data (i32.const 240) "\89PNG\0d\0a\1a\0aHERO")
    (data (i32.const 260) "{}")
    (data (i32.const 280) "flux-2")
    (data (i32.const 300) "{\"status\":\"ok\",\"cached\":true}")
    (data (i32.const 360) "{\"status\":\"ok\",\"cached\":false}")
    (data (i32.const 420) "err")

    (func $fail (result i32)
      (i32.store8 (i32.const 4200) (i32.const 1))
      (i32.store (i32.const 4204) (i32.const 420))
      (i32.store (i32.const 4208) (i32.const 3))
      (i32.store (i32.const 4212) (i32.const 420))
      (i32.store (i32.const 4216) (i32.const 3))
      (i32.store8 (i32.const 4220) (i32.const 0))
      (i32.const 4200)
    )

    (func (export "invoke") (param i32 i32 i32 i32) (result i32)
      (local $art i32)
      (local $hit i32)
      (call $prog (i32.const 100) (i32.const 6) (i32.const 1) (f32.const 0.5) (i32.const 0) (i32.const 0) (i32.const 0))
      (call $log (i32.const 1) (i32.const 120) (i32.const 22))
      (call $prev (i32.const 220) (i32.const 9) (i32.const 240) (i32.const 12) (i32.const 2000))
      (if (i32.ne (i32.load8_u (i32.const 2000)) (i32.const 0)) (then (return (call $fail))))

      ;; discover + guide
      (call $disc (i32.const 260) (i32.const 2) (i32.const 2040))
      (if (i32.ne (i32.load8_u (i32.const 2040)) (i32.const 0)) (then (return (call $fail))))
      (call $guide (i32.const 280) (i32.const 6) (i32.const 2080))
      (if (i32.ne (i32.load8_u (i32.const 2080)) (i32.const 0)) (then (return (call $fail))))

      ;; memo-get -> if None (byte at +4 == 0), memo-put
      (call $mget (i32.const 160) (i32.const 7) (i32.const 2120))
      (if (i32.ne (i32.load8_u (i32.const 2120)) (i32.const 0)) (then (return (call $fail))))
      (local.set $hit (i32.load8_u (i32.const 2124)))
      (if (i32.eqz (local.get $hit))
        (then
          (call $mput (i32.const 160) (i32.const 7) (i32.const 180) (i32.const 8) (i32.const 2160))
          (if (i32.ne (i32.load8_u (i32.const 2160)) (i32.const 0)) (then (return (call $fail))))
        )
      )

      ;; write-output + emit-output("hero")
      (call $write (i32.const 200) (i32.const 4) (i32.const 220) (i32.const 9) (i32.const 240) (i32.const 12) (i32.const 2200))
      (if (i32.ne (i32.load8_u (i32.const 2200)) (i32.const 0)) (then (return (call $fail))))
      (local.set $art (i32.load (i32.const 2204)))
      (call $emit (i32.const 200) (i32.const 4) (local.get $art) (i32.const 2240))
      (call $drop (local.get $art))
      (if (i32.ne (i32.load8_u (i32.const 2240)) (i32.const 0)) (then (return (call $fail))))

      (i32.store8 (i32.const 4200) (i32.const 0))
      (if (local.get $hit)
        (then
          (i32.store (i32.const 4204) (i32.const 300))
          (i32.store (i32.const 4208) (i32.const 29))
        )
        (else
          (i32.store (i32.const 4204) (i32.const 360))
          (i32.store (i32.const 4208) (i32.const 30))
        )
      )
      (i32.const 4200)
    )
  )

  (core instance $ci (instantiate $core (with "mem" (instance $mem_inst)) (with "h" (instance $hc))))
  (alias core export $ci "invoke" (core func $c_invoke))
  (func (export "invoke") (param "entrypoint" string) (param "request-json" string) (result (result string (error $herr)))
    (canon lift (core func $c_invoke) (memory $mem) (realloc $realloc))
  )
)
"#,
        )
        .expect("valid demo component")
    }

    #[test]
    fn weightless_wasm_runs_in_process_on_unified_runs_with_memo_outputs_preview_and_cache() {
        use std::time::Instant;
        let dir = tempfile::tempdir().unwrap();
        let engine_dir = dir.path().join("engine");
        let gens_dir = engine_dir.join("generations");
        let store = crate::storage::open(&dir.path().join("store")).unwrap();
        let machine = Machine::new(store.clone(), None).unwrap();
        let service = Service::open(&engine_dir, &gens_dir, 2, store.clone()).unwrap();
        let cfg: GpuConfig = serde_json::from_value(json!({ "devices": "" })).unwrap();
        let pool = Pool::new(&engine_dir.join("pool"), cfg.checked().unwrap(), store).unwrap();
        service.configure_pool(pool.clone()).unwrap();
        let publisher = Publisher::new(machine.clone());
        service.configure_publisher(publisher.clone());
        let objects = Arc::new(crate::objects::Objects::new(service.engine.clone()));
        let runs = Arc::new(Runs {
            service: service.clone(),
            objects: objects.clone(),
            publisher,
            own_hub: None,
            contexts: Default::default(),
            projection: Default::default(),
            wasm_memo: Default::default(),
            need_fetches: Default::default(),
        });
        let _calls = Calls::configure(&service, machine, Some(&runs)).unwrap();
        let actor = VerifiedActor {
            public_key: [7u8; 32],
            owner: true,
            owns_machine: true,
        };
        let actor_str = crate::runs::actor_id(actor);

        let wasm_bytes = build_in_process_demo_wasm();
        let wasm_sha = sha256::hex_digest(&wasm_bytes);
        let iface = json!({
            "format": "cozy.package/1",
            "package": "acme/demo",
            "release": "0.1.0",
            "module": { "sha256": wasm_sha, "length": wasm_bytes.len(), "world": "cozy:package@0.3.0" },
            "functions": [{
                "name": "run",
                "accelerator": false,
                "request": { "fields": [] },
                "result": { "fields": [] },
                "models": []
            }]
        });
        let card_doc = json!({
            "interface": iface,
            "digest": format!("sha256:{wasm_sha}"),
            "wasm": { "sha256": wasm_sha, "length": wasm_bytes.len(), "wit_version": "cozy:package@0.3.0", "url": "" }
        });
        let card_bytes = serde_json::to_vec(&card_doc).unwrap();
        let card_digest = format!("sha256:{}", sha256::hex_digest(&card_bytes));
        objects.carried(&actor_str, &card_digest, &card_bytes).unwrap();
        objects
            .carried(&actor_str, &format!("sha256:{wasm_sha}"), &wasm_bytes)
            .unwrap();

        let run_once = |req_id: &str| {
            let req = v1::RunRequest {
                id: req_id.into(),
                spec: v1::RunSpec {
                    kind: v1::RunKind::Call,
                    source: Some(v1::Source::Release(v1::Release {
                        package: "acme/demo".into(),
                        release: "0.1.0".into(),
                        card: card_digest.clone(),
                        ..Default::default()
                    })),
                    entrypoint: "run".into(),
                    payload: Some(v1::Json::parse("{}").unwrap()),
                    ..Default::default()
                },
            };
            let admitted = runs.accept(actor, vec![req]).unwrap();
            assert!(admitted[0].is_ok(), "admit failed: {:?}", admitted[0]);
            let mut log = RunLog::default();
            let mut saw_log = false;
            let mut saw_product = false;
            let deadline = Instant::now() + Duration::from_secs(10);
            let outcome = 'wait: loop {
                assert!(Instant::now() < deadline, "timed out waiting for {req_id}");
                for ev in runs.read(actor, req_id, &mut log).unwrap() {
                    match ev.event {
                        v1::Event::Log(line) if line.text.contains("hello from engine wasm") => {
                            saw_log = true;
                        }
                        v1::Event::Product(p) if p.output == "hero" => {
                            saw_product = true;
                        }
                        v1::Event::Outcome(o) => break 'wait o,
                        _ => {}
                    }
                }
                std::thread::sleep(Duration::from_millis(10));
            };
            (outcome, saw_log, saw_product)
        };

        let (o1, log1, prod1) = run_once("inproc-wasm-1");
        assert_eq!(o1.status, "succeeded", "run 1 failed: {o1:?}");
        assert!(log1, "expected guest log on run 1");
        assert!(prod1, "expected emitted hero output product on run 1");
        let r1: Value = serde_json::from_str(o1.result.as_ref().unwrap().get()).unwrap();
        assert_eq!(r1["cached"], false);
        assert_eq!(pool.wasm_packages().cached_count(), 1);

        let snap = runs.open_output(actor, "inproc-wasm-1", "hero", None).unwrap();
        let mut out_bytes = Vec::new();
        for (mut part, _) in snap.parts {
            part.read_to_end(&mut out_bytes).unwrap();
        }
        assert_eq!(out_bytes, b"\x89PNG\r\n\x1a\nHERO");
        assert_eq!(snap.media_type, "image/png");

        // Second run hits BOTH CompiledPackageCache (still 1 entry) AND MemoStore (`cached: true`)!
        let (o2, _, _) = run_once("inproc-wasm-2");
        assert_eq!(o2.status, "succeeded", "run 2 failed: {o2:?}");
        let r2: Value = serde_json::from_str(o2.result.as_ref().unwrap().get()).unwrap();
        assert_eq!(r2["cached"], true);
        assert_eq!(pool.wasm_packages().cached_count(), 1);

        service.stop();
    }

    #[test]
    fn call_memo_keys_cover_target_and_input_and_never_collide_with_memo_put() {
        let mk = |target: &str, input: &str, key: &str| CallSpec {
            target: target.into(),
            input_json: input.into(),
            memo_key: Some(key.into()),
        };
        let base = call_memo(&mk("_/flux-2/image", "{}", "shared-step-key")).unwrap();
        assert!(base.starts_with("call "), "call_memo must stay disjoint from memo-put keys");
        assert_eq!(base, call_memo(&mk(" _/flux-2/image ", "{}", "shared-step-key")).unwrap());
        assert_ne!(base, call_memo(&mk("_/flux-2/edit", "{}", "shared-step-key")).unwrap());
        assert_ne!(base, call_memo(&mk("_/flux-2/image", r#"{"seed":2}"#, "shared-step-key")).unwrap());
        assert_ne!(base, "shared-step-key");
        assert!(call_memo(&CallSpec { target: "_/flux-2/image".into(), input_json: "{}".into(), memo_key: None }).is_none());
    }
}
