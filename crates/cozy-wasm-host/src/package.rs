//! Unified sandboxed `.wasm` package host (`cozy:package@0.3.0` + `cozy:media/ops@0.2.0`).

#[cfg(feature = "wasm")]
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[cfg(feature = "wasm")]
use base64::Engine as _;
use executor_api::{Output, StagedInputs};
use platform::durable;
use serde_json::{Map, Value, json};

#[cfg(feature = "wasm")]
use crate::{
    EventBudget, LogLevel, MAX_ARTIFACT_HANDLES, MAX_LOG_BYTES, MAX_MEMO_VALUE_BYTES,
    MAX_PREVIEW_BYTES, MAX_PROGRESS_STR_BYTES, MediaHandleTable, truncate_utf8_slice,
    validate_memo_key, validate_mime, validate_output_name,
};
use crate::{
    CancelSignal, HostError, WasmError, WasmSandboxConfig, read_wasm_file_bounded,
    validate_wasm_bytes,
};

/// Metadata describing an artifact exposed to a guest via `resource artifact`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArtifactDescriptor {
    pub id: String,
    pub media_type: String,
}

/// Specification for a single tool call (`cozy:package/host@0.3.0.call` / `call-batch`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CallSpec {
    pub target: String,
    pub input_json: String,
    pub memo_key: Option<String>,
}

/// Output of a completed tool call, including descriptors for owned RAII `artifact` resources.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CallOutput {
    pub result_json: String,
    pub artifacts: Vec<ArtifactDescriptor>,
}

/// Request to a local Cozy LLM/VLM model (`llm-ask`).
#[derive(Clone, Debug, PartialEq)]
pub struct LlmRequest {
    pub model: Option<String>,
    pub system: Option<String>,
    pub prompt: String,
    pub images: Vec<String>,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub json_schema: Option<String>,
}

/// Response returned by `llm-ask`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LlmResponse {
    pub text: String,
    pub model: String,
    pub finish_reason: Option<String>,
}

/// The language model asked when a request names none.
const DEFAULT_LLM_TARGET: &str = "_/qwen3.5/ask";

impl LlmRequest {
    /// The function this question goes to.
    pub fn target(&self) -> String {
        match self
            .model
            .as_deref()
            .map(str::trim)
            .filter(|m| !m.is_empty())
        {
            Some(m) if m.contains('/') => m.to_owned(),
            Some(m) => format!("{m}/ask"),
            None => DEFAULT_LLM_TARGET.to_owned(),
        }
    }

    /// Its input, as a language model's `ask` declares it.
    pub fn ask_input(&self) -> Result<String, HostError> {
        let mut input = Map::new();
        input.insert("prompt".into(), json!(self.prompt));
        if !self.images.is_empty() {
            input.insert("images".into(), json!(self.images));
        }
        if let Some(system) = &self.system {
            input.insert("system".into(), json!(system));
        }
        if let Some(max_tokens) = self.max_tokens {
            input.insert("max_tokens".into(), json!(max_tokens));
        }
        if let Some(temperature) = self.temperature {
            input.insert("temperature".into(), json!(temperature));
        }
        if let Some(schema) = self
            .json_schema
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let schema: Value = serde_json::from_str(schema).map_err(|e| {
                HostError::invalid_input(format!("llm-ask json_schema is not valid JSON: {e}"))
            })?;
            if !schema.is_object() {
                return Err(HostError::invalid_input(
                    "llm-ask json_schema must be a JSON object",
                ));
            }
            input.insert("schema".into(), schema);
        }
        api::builtins::plain_sampling(&self.target(), &mut input);
        Ok(Value::Object(input).to_string())
    }
}

impl LlmResponse {
    /// The answer in a finished call's result: the function's own result, or a run's record that holds it as `result`.
    pub fn from_result(model: String, result_json: String) -> Self {
        fn text(value: &Value) -> Option<String> {
            if let Some(text) = value.as_str() {
                return Some(text.to_owned());
            }
            value["texts"][0].as_str().map(str::to_owned).or_else(|| {
                ["text", "response", "output", "content", "answer"]
                    .into_iter()
                    .find_map(|key| value[key].as_str().map(str::to_owned))
            })
        }
        let parsed: Value = serde_json::from_str(&result_json).unwrap_or_default();
        let finish_reason = parsed["result"]["finish_reason"]
            .as_str()
            .or_else(|| parsed["finish_reason"].as_str())
            .map(str::to_owned);
        Self {
            text: text(&parsed["result"])
                .or_else(|| text(&parsed))
                .unwrap_or(result_json),
            model,
            finish_reason,
        }
    }
}

/// Live events emitted by a guest package via `progress`, `log`, and `report-preview`.
#[derive(Clone, Debug, PartialEq)]
pub enum WasmHostEvent {
    Progress {
        stage: String,
        fraction: Option<f32>,
        detail: Option<String>,
    },
    Log {
        level: &'static str,
        msg: String,
    },
    Preview {
        mime: String,
        bytes: Vec<u8>,
    },
}

/// Host sink receiving progress, log, and preview events during a Wasm package invocation.
pub trait EventSink: Send {
    fn on_event(&mut self, event: WasmHostEvent);
}

/// No-op event sink used for offline `describe()` calls or silent invocations.
pub struct NullEventSink;
impl EventSink for NullEventSink {
    fn on_event(&mut self, _event: WasmHostEvent) {}
}

/// Zero-copy shared or inline byte backing granted to a Wasm package from a child call (`cl-1495`).
#[derive(Clone)]
pub struct GrantedBytes(Arc<dyn AsRef<[u8]> + Send + Sync>);

impl GrantedBytes {
    pub fn from_vec(bytes: Vec<u8>) -> Self {
        Self(Arc::new(bytes))
    }

    pub fn from_shared<T: AsRef<[u8]> + Send + Sync + 'static>(shared: T) -> Self {
        Self(Arc::new(shared))
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        (*self.0).as_ref()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.as_slice().len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.as_slice().is_empty()
    }
}

impl fmt::Debug for GrantedBytes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "GrantedBytes({} bytes)", self.len())
    }
}

/// One child media artifact granted into a Wasm package's readable inputs (`cl-1495`).
#[derive(Clone, Debug)]
pub struct GrantedInput {
    pub handle: String,
    pub bytes: GrantedBytes,
}

/// Output registered by a guest via `emit-output(name, art)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmittedOutput {
    pub name: String,
    pub artifact_ref: String,
    pub media_type: String,
}

/// Default `discover` response backed by the built-in prompting/lineage guide registry.
pub fn default_discover(query_json: &str) -> Result<String, HostError> {
    let query: Value = if query_json.trim().is_empty() {
        json!({})
    } else {
        serde_json::from_str(query_json).map_err(|e| {
            HostError::invalid_input(format!("discover query is not valid JSON: {e}"))
        })?
    };
    let filter = query
        .get("query")
        .or_else(|| query.get("q"))
        .and_then(Value::as_str)
        .map(str::to_ascii_lowercase);
    let guides: Vec<Value> = api::guides::all()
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
            json!({
                "lineage": g.lineage,
                "family": g.family,
                "summary": g.summary,
            })
        })
        .collect();
    Ok(json!({ "models": guides }).to_string())
}

/// Default `guide` lookup backed by `api::guides`.
pub fn default_guide(model: &str) -> Result<String, HostError> {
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
        format!("no guide for {asked:?}; available: {}", known.join(", ")),
        false,
    ))
}

/// Host backend implementing `cozy:package/host@0.3.0` operations.
pub trait PackageHostBackend: Send {
    /// Execute a single Cozy tool call (`call(spec)`).
    fn call(&mut self, spec: CallSpec) -> Result<CallOutput, HostError>;

    /// Execute a bounded batch of Cozy tool calls in parallel, preserving input order.
    fn call_batch(
        &mut self,
        specs: Vec<CallSpec>,
        max_concurrency: usize,
    ) -> Result<Vec<Result<CallOutput, HostError>>, HostError> {
        let _ = max_concurrency;
        Ok(specs.into_iter().map(|spec| self.call(spec)).collect())
    }

    /// Ask a local Cozy LLM/VLM model a single-turn question (`llm-ask`).
    fn llm_ask(&mut self, req: LlmRequest) -> Result<LlmResponse, HostError> {
        let target = req.target();
        let output = self.call(CallSpec {
            target: target.clone(),
            input_json: req.ask_input()?,
            memo_key: None,
        })?;
        Ok(LlmResponse::from_result(target, output.result_json))
    }

    /// Fetch a memoized value by key from the actor-scoped memo/object store.
    fn memo_get(&mut self, _key: &str) -> Result<Option<Vec<u8>>, HostError> {
        Ok(None)
    }

    /// Store a memoized value by key into the actor-scoped memo/object store.
    fn memo_put(&mut self, _key: &str, _value: &[u8]) -> Result<(), HostError> {
        Ok(())
    }

    /// Look up a named input and return its artifact descriptor (optional; host also checks
    /// `PackageInvokeContext::allowed_inputs` for staged spool inputs).
    fn get_input(&mut self, _name: &str) -> Option<ArtifactDescriptor> {
        None
    }

    /// Read raw bytes of a live non-spool artifact handle, bounded by `max_bytes`.
    fn read_artifact_bytes(
        &mut self,
        artifact_id: &str,
        _max_bytes: usize,
    ) -> Result<Vec<u8>, HostError> {
        Err(HostError::new(
            "artifact_unreadable",
            format!("artifact {artifact_id:?} bytes are unavailable in this backend"),
            false,
        ))
    }

    /// Register a named output referencing `artifact_id` and return the canonical ref.
    fn emit_output(
        &mut self,
        _name: &str,
        artifact_id: &str,
        _media_type: &str,
    ) -> Result<String, HostError> {
        Ok(artifact_id.to_owned())
    }

    /// Called automatically when `write-output` writes a new spool artifact so backends can
    /// record its exact `media_type` alongside `asset_ref`.
    fn on_write_output(&mut self, _name: &str, _asset_ref: &str, _media_type: &str) {}

    /// Called automatically when the last guest RAII `artifact` handle for `artifact_id` drops.
    /// Backends use this to release un-emitted intermediate artifact leases early.
    fn on_artifact_dropped(&mut self, _artifact_id: &str, _was_emitted: bool) {}

    /// Discover models, LoRAs, or tools matching `query_json`.
    fn discover(&mut self, query_json: &str) -> Result<String, HostError> {
        default_discover(query_json)
    }

    /// Fetch the prompting/lineage guide JSON for `model`.
    fn guide(&mut self, model: &str) -> Result<String, HostError> {
        default_guide(model)
    }
}

/// Default package backend refusing `call` and `llm-ask` when no Engine/broker callback is attached.
pub struct UnavailablePackageBackend;
impl PackageHostBackend for UnavailablePackageBackend {
    fn call(&mut self, spec: CallSpec) -> Result<CallOutput, HostError> {
        Err(HostError::new(
            "builtin_unavailable",
            format!(
                "call({:?}) requires an attached Engine/Strassen dispatcher",
                spec.target
            ),
            false,
        ))
    }
}

/// Per-invocation context passed into [`CompiledPackage::invoke`].
pub struct PackageInvokeContext {
    pub request_id: String,
    pub entrypoint: String,
    pub request_json: String,
    pub spool: PathBuf,
    pub max_output_bytes: u64,
    pub allowed_inputs: StagedInputs,
    pub cancel: CancelSignal,
    pub timed_out: Arc<AtomicBool>,
    pub deadline: Option<Instant>,
    /// Whether live previews were explicitly enabled/requested for this invocation.
    /// When `false`, `report-preview` drops frames at the host boundary without queuing.
    pub previews_enabled: bool,
    /// Optional hook invoked from the watchdog thread immediately when `deadline` expires
    /// (e.g. to cancel active child runs in Engine).
    pub on_timeout: Option<Box<dyn FnOnce() + Send>>,
}

/// Successful outcome of a single Wasm package invocation.
#[derive(Clone, Debug)]
pub struct PackageInvokeResult {
    pub response_json: String,
    pub outputs: Vec<Output>,
    pub emitted_outputs: Vec<EmittedOutput>,
    pub fuel_consumed: u64,
}

fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[cfg_attr(not(feature = "wasm"), allow(dead_code))]
fn write_spool_output_checked(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| format!("spool file {} has no non-empty parent directory", path.display()))?;
    fs::create_dir_all(parent)
        .map_err(|e| format!("failed to create spool dir {}: {e}", parent.display()))?;
    if let Ok(meta) = fs::symlink_metadata(parent)
        && meta.file_type().is_symlink()
    {
        return Err(format!(
            "refusing to write through symlink spool {}",
            parent.display()
        ));
    }
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => {
            return Err(format!(
                "refusing to write through symlinked spool file {}",
                path.display()
            ));
        }
        Ok(_) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(format!("cannot stat spool file {}: {e}", path.display())),
    }

    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("artifact");
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    for _ in 0..32 {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        let nonce = mix64(nanos ^ (u64::from(std::process::id()) << 16) ^ seq);
        let tmp_path = parent.join(format!(".{file_name}.{nonce:016x}.tmp"));
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        match durable::open_nofollow(&tmp_path, &opts).map_err(io::Error::from) {
            Ok(mut file) => {
                if let Err(err) = file.write_all(bytes).and_then(|()| file.flush()) {
                    drop(file);
                    let _ = fs::remove_file(&tmp_path);
                    return Err(format!("failed to write output {}: {err}", path.display()));
                }
                drop(file);
                if let Err(err) = fs::rename(&tmp_path, path) {
                    let _ = fs::remove_file(&tmp_path);
                    return Err(format!("failed to finalize output {}: {err}", path.display()));
                }
                return Ok(());
            }
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => {
                return Err(format!(
                    "failed to create temp spool output {}: {err}",
                    tmp_path.display()
                ));
            }
        }
    }
    Err(format!(
        "exhausted unique temp file attempts writing spool output {}",
        path.display()
    ))
}

#[cfg_attr(not(feature = "wasm"), allow(dead_code))]
fn read_regular_file_bounded(
    path: &Path,
    max_bytes: usize,
    label: &str,
) -> Result<Vec<u8>, HostError> {
    let meta = fs::symlink_metadata(path)
        .map_err(|e| HostError::new("io_error", format!("cannot stat {label}: {e}"), false))?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Err(HostError::new(
            "invalid_input",
            format!("refusing symlink or non-regular file for {label}"),
            false,
        ));
    }
    let mut opts = OpenOptions::new();
    opts.read(true);
    let mut file = durable::open_nofollow(path, &opts)
        .map_err(|e| HostError::new("io_error", format!("cannot open {label}: {e}"), false))?;
    let mut bytes = Vec::with_capacity((meta.len() as usize).min(max_bytes));
    Read::by_ref(&mut file)
        .take((max_bytes as u64) + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| HostError::new("io_error", format!("cannot read {label}: {e}"), false))?;
    if bytes.len() > max_bytes {
        return Err(HostError::new(
            "input_limit_exceeded",
            format!("{label} exceeds {max_bytes} byte limit"),
            false,
        ));
    }
    Ok(bytes)
}

#[cfg(feature = "wasm")]
mod runtime {
    use super::*;
    use crate::sandbox::wasmtime_support::{
        TrackingLimits, WatchdogGuard, build_sandbox_engine, classify_error,
    };
    use wasmtime::component::{Component, InstancePre, Linker, Resource};
    use wasmtime::{Engine, Store, UpdateDeadline};

    #[allow(unreachable_pub)]
    mod bindings {
        wasmtime::component::bindgen!({
            path: "wit",
            world: "cozy:%package/guest@0.3.0",
        });
    }

    use bindings::cozy::media::ops as wit_media;
    use bindings::cozy::package::host as wit_host;

    impl From<HostError> for wit_host::Error {
        fn from(err: HostError) -> Self {
            Self {
                code: err.code,
                message: err.message,
                retryable: err.retryable,
            }
        }
    }

    impl From<wit_host::LogLevel> for LogLevel {
        fn from(level: wit_host::LogLevel) -> Self {
            match level {
                wit_host::LogLevel::Debug => LogLevel::Debug,
                wit_host::LogLevel::Info => LogLevel::Info,
                wit_host::LogLevel::Warn => LogLevel::Warn,
                wit_host::LogLevel::Error => LogLevel::Error,
            }
        }
    }

    #[derive(Clone)]
    enum ArtifactBacking {
        Backend,
        SpoolFile(PathBuf),
        InMemory(GrantedBytes),
    }

    struct ArtifactEntry {
        id: String,
        media_type: String,
        backing: ArtifactBacking,
    }

    struct ArtifactTable {
        next_rep: u32,
        entries: BTreeMap<u32, ArtifactEntry>,
        ref_counts: BTreeMap<String, usize>,
        emitted_ids: BTreeSet<String>,
    }

    impl ArtifactTable {
        fn new() -> Self {
            Self {
                next_rep: 1,
                entries: BTreeMap::new(),
                ref_counts: BTreeMap::new(),
                emitted_ids: BTreeSet::new(),
            }
        }

        fn insert(
            &mut self,
            id: String,
            media_type: String,
            backing: ArtifactBacking,
        ) -> Result<Resource<wit_host::Artifact>, HostError> {
            if self.entries.len() >= MAX_ARTIFACT_HANDLES {
                return Err(HostError::new(
                    "artifact_handle_limit_exceeded",
                    format!("at most {MAX_ARTIFACT_HANDLES} live artifact handles permitted"),
                    false,
                ));
            }
            let rep = self.next_rep;
            self.next_rep = self.next_rep.checked_add(1).ok_or_else(|| {
                HostError::internal("exhausted artifact resource handle space")
            })?;
            *self.ref_counts.entry(id.clone()).or_insert(0) += 1;
            self.entries.insert(
                rep,
                ArtifactEntry {
                    id,
                    media_type,
                    backing,
                },
            );
            Ok(Resource::new_own(rep))
        }

        fn get(&self, rep: u32) -> Option<&ArtifactEntry> {
            self.entries.get(&rep)
        }

        fn mark_emitted(&mut self, artifact_id: &str) {
            self.emitted_ids.insert(artifact_id.to_owned());
        }

        fn has_live(&self, artifact_id: &str) -> bool {
            self.ref_counts.contains_key(artifact_id)
        }

        fn is_emitted(&self, artifact_id: &str) -> bool {
            self.emitted_ids.contains(artifact_id)
        }

        /// Remove handle `rep`. Returns `Some((artifact_id, was_emitted))` when the last live
        /// handle referencing `artifact_id` is released.
        fn remove(&mut self, rep: u32) -> Option<(String, bool)> {
            let entry = self.entries.remove(&rep)?;
            let last = match self.ref_counts.get_mut(&entry.id) {
                Some(count) if *count > 1 => {
                    *count -= 1;
                    false
                }
                _ => {
                    self.ref_counts.remove(&entry.id);
                    true
                }
            };
            if last {
                let was_emitted = self.emitted_ids.contains(&entry.id);
                Some((entry.id, was_emitted))
            } else {
                None
            }
        }

        /// Drain all remaining live handles on store teardown.
        fn drain_all(&mut self) -> Vec<(String, bool)> {
            let reps: Vec<u32> = self.entries.keys().copied().collect();
            let mut released = Vec::new();
            for rep in reps {
                if let Some(item) = self.remove(rep) {
                    released.push(item);
                }
            }
            released
        }
    }

    struct PackageHostState {
        limits: TrackingLimits,
        request_id: String,
        spool: PathBuf,
        max_input_bytes: usize,
        max_output_bytes: u64,
        max_output_count: usize,
        max_tool_calls: u32,
        tool_calls: u32,
        max_batch_size: usize,
        max_batch_concurrency: usize,
        total_output_bytes: u64,
        previews_enabled: bool,
        event_budget: EventBudget,
        cancel_flag: Arc<AtomicBool>,
        timed_out: Arc<AtomicBool>,
        allowed_inputs: StagedInputs,
        granted_inputs: BTreeMap<String, GrantedBytes>,
        outputs: Vec<Output>,
        emitted_outputs: Vec<EmittedOutput>,
        sink: Box<dyn EventSink>,
        backend: Box<dyn PackageHostBackend>,
        artifacts: ArtifactTable,
        media: MediaHandleTable,
    }

    impl Drop for PackageHostState {
        fn drop(&mut self) {
            for (artifact_id, was_emitted) in self.artifacts.drain_all() {
                self.backend.on_artifact_dropped(&artifact_id, was_emitted);
            }
        }
    }

    impl PackageHostState {
        fn check_active(&self) -> Result<(), HostError> {
            if self.cancel_flag.load(Ordering::Acquire) {
                return Err(HostError::cancelled());
            }
            if self.timed_out.load(Ordering::Acquire) {
                return Err(HostError::timed_out());
            }
            Ok(())
        }

        fn total_output_entries(&self) -> usize {
            self.outputs.len().saturating_add(self.emitted_outputs.len())
        }

        fn convert_call_output(
            &mut self,
            output: CallOutput,
        ) -> Result<wit_host::CallOutput, HostError> {
            let mut handles = Vec::with_capacity(output.artifacts.len());
            let mut iter = output.artifacts.into_iter();
            while let Some(desc) = iter.next() {
                let id = desc.id.clone();
                match self
                    .artifacts
                    .insert(desc.id, desc.media_type, ArtifactBacking::Backend)
                {
                    Ok(h) => handles.push(h),
                    Err(err) => {
                        for h in handles {
                            if let Some((dropped_id, emitted)) = self.artifacts.remove(h.rep()) {
                                self.backend.on_artifact_dropped(&dropped_id, emitted);
                            }
                        }
                        let mut uninserted = BTreeSet::new();
                        uninserted.insert(id);
                        for rem in iter {
                            uninserted.insert(rem.id);
                        }
                        for dropped_id in uninserted {
                            if !self.artifacts.has_live(&dropped_id) {
                                let emitted = self.artifacts.is_emitted(&dropped_id);
                                self.backend.on_artifact_dropped(&dropped_id, emitted);
                            }
                        }
                        return Err(err);
                    }
                }
            }
            Ok(wit_host::CallOutput {
                result_json: output.result_json,
                artifacts: handles,
            })
        }
    }

    impl wit_host::HostArtifact for PackageHostState {
        fn id(&mut self, rep: Resource<wit_host::Artifact>) -> String {
            self.artifacts
                .get(rep.rep())
                .map(|e| e.id.clone())
                .unwrap_or_default()
        }

        fn media_type(&mut self, rep: Resource<wit_host::Artifact>) -> String {
            self.artifacts
                .get(rep.rep())
                .map(|e| e.media_type.clone())
                .unwrap_or_default()
        }

        fn read_bytes(
            &mut self,
            rep: Resource<wit_host::Artifact>,
        ) -> Result<Vec<u8>, wit_host::Error> {
            self.check_active().map_err(wit_host::Error::from)?;
            let (id, backing) = self
                .artifacts
                .get(rep.rep())
                .map(|e| (e.id.clone(), e.backing.clone()))
                .ok_or_else(|| {
                    wit_host::Error::from(HostError::invalid_input("unknown artifact handle"))
                })?;
            match backing {
                ArtifactBacking::SpoolFile(path) => {
                    read_regular_file_bounded(&path, self.max_input_bytes, &id)
                        .map_err(wit_host::Error::from)
                }
                ArtifactBacking::InMemory(bytes) => {
                    let slice = bytes.as_slice();
                    if slice.len() > self.max_input_bytes {
                        return Err(HostError::new(
                            "input_limit_exceeded",
                            format!("{id} exceeds {} byte limit", self.max_input_bytes),
                            false,
                        )
                        .into());
                    }
                    Ok(slice.to_vec())
                }
                ArtifactBacking::Backend => self
                    .backend
                    .read_artifact_bytes(&id, self.max_input_bytes)
                    .map_err(wit_host::Error::from),
            }
        }

        fn drop(&mut self, rep: Resource<wit_host::Artifact>) -> wasmtime::Result<()> {
            if let Some((artifact_id, was_emitted)) = self.artifacts.remove(rep.rep()) {
                self.backend.on_artifact_dropped(&artifact_id, was_emitted);
            }
            Ok(())
        }
    }

    impl wit_host::Host for PackageHostState {
        fn call(
            &mut self,
            spec: wit_host::CallSpec,
        ) -> Result<wit_host::CallOutput, wit_host::Error> {
            self.check_active().map_err(wit_host::Error::from)?;
            let target = spec.target.trim().to_owned();
            if target.is_empty() {
                return Err(HostError::invalid_input("call target must not be empty").into());
            }
            if let Some(ref key) = spec.memo_key {
                validate_memo_key(key)
                    .map_err(|msg| wit_host::Error::from(HostError::invalid_input(msg)))?;
            }
            if self.tool_calls >= self.max_tool_calls {
                return Err(HostError::new(
                    "tool_call_limit_exceeded",
                    format!(
                        "invocation exceeded max {} tool calls",
                        self.max_tool_calls
                    ),
                    false,
                )
                .into());
            }
            self.tool_calls += 1;
            let output = self
                .backend
                .call(CallSpec {
                    target,
                    input_json: spec.input_json,
                    memo_key: spec.memo_key,
                })
                .map_err(wit_host::Error::from)?;
            self.convert_call_output(output)
                .map_err(wit_host::Error::from)
        }

        fn call_batch(
            &mut self,
            specs: Vec<wit_host::CallSpec>,
        ) -> Result<Vec<Result<wit_host::CallOutput, wit_host::Error>>, wit_host::Error> {
            self.check_active().map_err(wit_host::Error::from)?;
            if specs.is_empty() {
                return Ok(Vec::new());
            }
            if specs.len() > self.max_batch_size {
                return Err(HostError::new(
                    "batch_limit_exceeded",
                    format!(
                        "call-batch size {} exceeds max {} items",
                        specs.len(),
                        self.max_batch_size
                    ),
                    false,
                )
                .into());
            }
            let count = u32::try_from(specs.len()).unwrap_or(u32::MAX);
            if self.tool_calls.saturating_add(count) > self.max_tool_calls {
                return Err(HostError::new(
                    "tool_call_limit_exceeded",
                    format!(
                        "call-batch ({count} items) would exceed max {} tool calls",
                        self.max_tool_calls
                    ),
                    false,
                )
                .into());
            }
            let mut normalized = Vec::with_capacity(specs.len());
            for spec in specs {
                let target = spec.target.trim().to_owned();
                if target.is_empty() {
                    return Err(
                        HostError::invalid_input("call-batch target must not be empty").into(),
                    );
                }
                if let Some(ref key) = spec.memo_key {
                    validate_memo_key(key)
                        .map_err(|msg| wit_host::Error::from(HostError::invalid_input(msg)))?;
                }
                normalized.push(CallSpec {
                    target,
                    input_json: spec.input_json,
                    memo_key: spec.memo_key,
                });
            }
            self.tool_calls = self.tool_calls.saturating_add(count);
            let results = self
                .backend
                .call_batch(normalized, self.max_batch_concurrency)
                .map_err(wit_host::Error::from)?;
            let mut wit_results = Vec::with_capacity(results.len());
            for res in results {
                match res {
                    Ok(out) => match self.convert_call_output(out) {
                        Ok(wit_out) => wit_results.push(Ok(wit_out)),
                        Err(err) => wit_results.push(Err(err.into())),
                    },
                    Err(err) => wit_results.push(Err(err.into())),
                }
            }
            Ok(wit_results)
        }

        fn llm_ask(
            &mut self,
            req: wit_host::LlmRequest,
        ) -> Result<wit_host::LlmResponse, wit_host::Error> {
            self.check_active().map_err(wit_host::Error::from)?;
            if req.prompt.trim().is_empty() {
                return Err(HostError::invalid_input("llm-ask prompt must not be empty").into());
            }
            if self.tool_calls >= self.max_tool_calls {
                return Err(HostError::new(
                    "tool_call_limit_exceeded",
                    format!(
                        "invocation exceeded max {} tool calls",
                        self.max_tool_calls
                    ),
                    false,
                )
                .into());
            }
            self.tool_calls += 1;
            let resp = self
                .backend
                .llm_ask(LlmRequest {
                    model: req.model,
                    system: req.system,
                    prompt: req.prompt,
                    images: req.images,
                    max_tokens: req.max_tokens,
                    temperature: req.temperature,
                    json_schema: req.json_schema,
                })
                .map_err(wit_host::Error::from)?;
            Ok(wit_host::LlmResponse {
                text: resp.text,
                model: resp.model,
                finish_reason: resp.finish_reason,
            })
        }

        fn memo_get(&mut self, key: String) -> Result<Option<Vec<u8>>, wit_host::Error> {
            self.check_active().map_err(wit_host::Error::from)?;
            validate_memo_key(&key)
                .map_err(|msg| wit_host::Error::from(HostError::invalid_input(msg)))?;
            self.backend
                .memo_get(&key)
                .map_err(wit_host::Error::from)
        }

        fn memo_put(&mut self, key: String, value: Vec<u8>) -> Result<(), wit_host::Error> {
            self.check_active().map_err(wit_host::Error::from)?;
            validate_memo_key(&key)
                .map_err(|msg| wit_host::Error::from(HostError::invalid_input(msg)))?;
            if value.len() > MAX_MEMO_VALUE_BYTES {
                return Err(HostError::new(
                    "memo_value_too_large",
                    format!(
                        "memo value {} bytes exceeds {MAX_MEMO_VALUE_BYTES} byte limit",
                        value.len()
                    ),
                    false,
                )
                .into());
            }
            self.backend
                .memo_put(&key, &value)
                .map_err(wit_host::Error::from)
        }

        fn get_input(&mut self, name: String) -> Option<Resource<wit_host::Artifact>> {
            if name.is_empty() || name.contains("..") || name.contains('\0') {
                return None;
            }
            if let Some(granted) = self.granted_inputs.get(&name).cloned() {
                return self
                    .artifacts
                    .insert(
                        name,
                        "application/octet-stream".to_owned(),
                        ArtifactBacking::InMemory(granted),
                    )
                    .ok();
            }
            if let Some(desc) = self.backend.get_input(&name) {
                let backing = self
                    .allowed_inputs
                    .get(&name)
                    .map(|p| ArtifactBacking::SpoolFile(p.to_path_buf()))
                    .unwrap_or(ArtifactBacking::Backend);
                return self.artifacts.insert(desc.id, desc.media_type, backing).ok();
            }
            let path = self.allowed_inputs.get(&name)?.to_path_buf();
            self.artifacts
                .insert(
                    name,
                    "application/octet-stream".to_owned(),
                    ArtifactBacking::SpoolFile(path),
                )
                .ok()
        }

        fn write_output(
            &mut self,
            name: String,
            mime: String,
            bytes: Vec<u8>,
        ) -> Result<Resource<wit_host::Artifact>, wit_host::Error> {
            self.check_active().map_err(wit_host::Error::from)?;
            validate_output_name(&name)
                .map_err(|msg| wit_host::Error::from(HostError::invalid_input(msg)))?;
            let kind = validate_mime(&mime)
                .map_err(|msg| wit_host::Error::from(HostError::invalid_input(msg)))?;
            if self.total_output_entries() >= self.max_output_count {
                return Err(HostError::new(
                    "output_count_limit_exceeded",
                    format!(
                        "invocation exceeded max {} outputs",
                        self.max_output_count
                    ),
                    false,
                )
                .into());
            }
            let size = bytes.len() as u64;
            let next_total = self.total_output_bytes.saturating_add(size);
            if next_total > self.max_output_bytes {
                return Err(HostError::new(
                    "output_budget_exceeded",
                    format!(
                        "output budget exceeded ({next_total} > {} bytes)",
                        self.max_output_bytes
                    ),
                    false,
                )
                .into());
            }
            let idx = self.outputs.len();
            let asset_ref = format!("attempt:{}/{kind}/{idx}", self.request_id);
            let media_type = mime.trim().to_owned();
            let (backing, inline_bytes_b64) = if self.spool.as_os_str().is_empty() {
                if bytes.len() >= executor_api::INLINE_RESULT_MAX_BYTES {
                    return Err(HostError::new(
                        "spool_required",
                        format!(
                            "output {name:?} ({} bytes) exceeds inline limit without a spool directory",
                            bytes.len()
                        ),
                        false,
                    )
                    .into());
                }
                let encoded = base64::engine::general_purpose::STANDARD.encode(&bytes);
                (
                    ArtifactBacking::InMemory(GrantedBytes::from_vec(bytes)),
                    Some(encoded),
                )
            } else {
                let spool_file = self.spool.join(format!("{kind}-{idx}"));
                write_spool_output_checked(&spool_file, &bytes)
                    .map_err(|msg| wit_host::Error::from(HostError::new("io_error", msg, false)))?;
                (ArtifactBacking::SpoolFile(spool_file), None)
            };
            let handle = self
                .artifacts
                .insert(asset_ref.clone(), media_type.clone(), backing)
                .map_err(wit_host::Error::from)?;
            self.artifacts.mark_emitted(&asset_ref);
            self.backend.on_write_output(&name, &asset_ref, &media_type);
            self.total_output_bytes = next_total;
            self.outputs.push(Output {
                output_id: name,
                asset_ref,
                kind: kind.to_owned(),
                media_type,
                size_bytes: Some(size),
                inline_bytes_b64,
                blob_id: String::new(),
            });
            Ok(handle)
        }

        fn emit_output(
            &mut self,
            name: String,
            art: Resource<wit_host::Artifact>,
        ) -> Result<(), wit_host::Error> {
            self.check_active().map_err(wit_host::Error::from)?;
            validate_output_name(&name)
                .map_err(|msg| wit_host::Error::from(HostError::invalid_input(msg)))?;
            if self.total_output_entries() >= self.max_output_count {
                return Err(HostError::new(
                    "output_count_limit_exceeded",
                    format!(
                        "invocation exceeded max {} outputs",
                        self.max_output_count
                    ),
                    false,
                )
                .into());
            }
            let (artifact_id, media_type) = self
                .artifacts
                .get(art.rep())
                .map(|e| (e.id.clone(), e.media_type.clone()))
                .ok_or_else(|| {
                    wit_host::Error::from(HostError::invalid_input("unknown artifact handle"))
                })?;
            let canonical_ref = self
                .backend
                .emit_output(&name, &artifact_id, &media_type)
                .map_err(wit_host::Error::from)?;
            self.artifacts.mark_emitted(&artifact_id);
            if canonical_ref != artifact_id {
                self.artifacts.mark_emitted(&canonical_ref);
            }
            self.emitted_outputs.push(EmittedOutput {
                name,
                artifact_ref: canonical_ref,
                media_type,
            });
            Ok(())
        }

        fn progress(
            &mut self,
            stage: String,
            fraction: Option<f32>,
            detail: Option<String>,
        ) {
            let stage_slice = truncate_utf8_slice(&stage, MAX_PROGRESS_STR_BYTES);
            let detail_slice = detail
                .as_deref()
                .map(|d| truncate_utf8_slice(d, MAX_PROGRESS_STR_BYTES));
            let event_bytes = stage_slice
                .len()
                .saturating_add(detail_slice.map_or(0, str::len));
            if !self
                .event_budget
                .consume_progress(event_bytes, &self.request_id)
            {
                return;
            }
            let fraction = fraction
                .filter(|f| f.is_finite())
                .map(|f| f.clamp(0.0, 1.0));
            self.sink.on_event(WasmHostEvent::Progress {
                stage: stage_slice.to_owned(),
                fraction,
                detail: detail_slice.map(str::to_owned),
            });
        }

        fn log(&mut self, level: wit_host::LogLevel, msg: String) {
            let msg_slice = truncate_utf8_slice(&msg, MAX_LOG_BYTES);
            if !self
                .event_budget
                .consume_log(msg_slice.len(), &self.request_id)
            {
                return;
            }
            let lvl: LogLevel = level.into();
            self.sink.on_event(WasmHostEvent::Log {
                level: lvl.as_str(),
                msg: msg_slice.to_owned(),
            });
        }

        fn report_preview(
            &mut self,
            mime: String,
            bytes: Vec<u8>,
        ) -> Result<(), wit_host::Error> {
            if !self.previews_enabled {
                return Ok(());
            }
            let _ = validate_mime(&mime)
                .map_err(|msg| wit_host::Error::from(HostError::invalid_input(msg)))?;
            if bytes.is_empty() {
                return Err(
                    HostError::invalid_input("report-preview bytes must not be empty").into(),
                );
            }
            if bytes.len() > MAX_PREVIEW_BYTES {
                return Err(HostError::new(
                    "preview_too_large",
                    format!(
                        "report-preview payload {} bytes exceeds {MAX_PREVIEW_BYTES} byte limit",
                        bytes.len()
                    ),
                    false,
                )
                .into());
            }
            self.event_budget
                .consume_preview(bytes.len())
                .map_err(|msg| {
                    wit_host::Error::from(HostError::new("preview_budget_exceeded", msg, false))
                })?;
            self.sink.on_event(WasmHostEvent::Preview {
                mime: mime.trim().to_owned(),
                bytes,
            });
            Ok(())
        }

        fn discover(&mut self, query_json: String) -> Result<String, wit_host::Error> {
            self.check_active().map_err(wit_host::Error::from)?;
            self.backend
                .discover(&query_json)
                .map_err(wit_host::Error::from)
        }

        fn guide(&mut self, model: String) -> Result<String, wit_host::Error> {
            self.check_active().map_err(wit_host::Error::from)?;
            self.backend
                .guide(model.trim())
                .map_err(wit_host::Error::from)
        }
    }

    impl wit_media::HostImage for PackageHostState {
        fn drop(&mut self, rep: Resource<wit_media::Image>) -> wasmtime::Result<()> {
            self.media.drop_image(rep.rep());
            Ok(())
        }
    }

    impl wit_media::HostAudio for PackageHostState {
        fn drop(&mut self, rep: Resource<wit_media::Audio>) -> wasmtime::Result<()> {
            self.media.drop_audio(rep.rep());
            Ok(())
        }
    }

    impl wit_media::Host for PackageHostState {
        fn decode_image(&mut self, bytes: Vec<u8>) -> Result<Resource<wit_media::Image>, String> {
            let id = self.media.decode_image(&bytes)?;
            Ok(Resource::new_own(id))
        }

        fn image_meta(
            &mut self,
            img: Resource<wit_media::Image>,
        ) -> Result<wit_media::ImageInfo, String> {
            let info = self.media.image_meta(img.rep())?;
            Ok(wit_media::ImageInfo {
                width: info.width,
                height: info.height,
                channels: info.channels,
            })
        }

        fn resize_image(
            &mut self,
            img: Resource<wit_media::Image>,
            width: u32,
            height: u32,
            filter: String,
        ) -> Result<Resource<wit_media::Image>, String> {
            let id = self.media.resize_image(img.rep(), width, height, &filter)?;
            Ok(Resource::new_own(id))
        }

        fn crop_image(
            &mut self,
            img: Resource<wit_media::Image>,
            x: u32,
            y: u32,
            width: u32,
            height: u32,
        ) -> Result<Resource<wit_media::Image>, String> {
            let id = self.media.crop_image(img.rep(), x, y, width, height)?;
            Ok(Resource::new_own(id))
        }

        fn encode_image(
            &mut self,
            img: Resource<wit_media::Image>,
            format: String,
        ) -> Result<Vec<u8>, String> {
            self.media.encode_image(img.rep(), &format)
        }

        fn decode_audio(&mut self, bytes: Vec<u8>) -> Result<Resource<wit_media::Audio>, String> {
            let id = self.media.decode_audio(&bytes)?;
            Ok(Resource::new_own(id))
        }

        fn audio_meta(
            &mut self,
            aud: Resource<wit_media::Audio>,
        ) -> Result<wit_media::AudioInfo, String> {
            let info = self.media.audio_meta(aud.rep())?;
            Ok(wit_media::AudioInfo {
                sample_rate: info.sample_rate,
                channels: info.channels,
                frames: info.frames,
            })
        }

        fn encode_audio(
            &mut self,
            aud: Resource<wit_media::Audio>,
            format: String,
        ) -> Result<Vec<u8>, String> {
            self.media.encode_audio(aud.rep(), &format)
        }
    }

    /// Precompiled, link-validated WebAssembly Component Model package implementing
    /// `cozy:package@0.3.0` with zero WASI capabilities.
    pub struct CompiledPackage {
        engine: Engine,
        instance_pre: InstancePre<PackageHostState>,
        sha256: String,
        size_bytes: u64,
        config: WasmSandboxConfig,
    }

    impl CompiledPackage {
        /// Validate, compile, and link-check `.wasm` bytes against `cozy:package/guest@0.3.0`.
        pub fn from_bytes(
            bytes: &[u8],
            expected_sha256: Option<&str>,
            config: WasmSandboxConfig,
        ) -> Result<Self, WasmError> {
            let sha256 = validate_wasm_bytes(bytes, expected_sha256)?;
            let engine = build_sandbox_engine()?;
            let component =
                Component::new(&engine, bytes).map_err(|e| WasmError::Compile(format!("{e:#}")))?;

            let mut linker: Linker<PackageHostState> = Linker::new(&engine);
            bindings::Guest::add_to_linker::<_, wasmtime::component::HasSelf<_>>(
                &mut linker,
                |state| state,
            )
            .map_err(|e| WasmError::Instantiate(format!("package linker setup: {e}")))?;
            let instance_pre = linker
                .instantiate_pre(&component)
                .map_err(|e| WasmError::Instantiate(format!("{e}")))?;

            Ok(Self {
                engine,
                instance_pre,
                sha256,
                size_bytes: bytes.len() as u64,
                config,
            })
        }

        /// Load, verify, compile, and link-check a `.wasm` package component file from disk.
        pub fn from_file(
            path: &Path,
            expected_sha256: Option<&str>,
            config: WasmSandboxConfig,
        ) -> Result<Self, WasmError> {
            let bytes = read_wasm_file_bounded(path)?;
            Self::from_bytes(&bytes, expected_sha256, config)
        }

        pub fn sha256(&self) -> &str {
            &self.sha256
        }

        pub fn size_bytes(&self) -> u64 {
            self.size_bytes
        }

        pub fn config(&self) -> &WasmSandboxConfig {
            &self.config
        }

        /// Call the optional `describe() -> string` export if the component provides it.
        pub fn describe(&self) -> Result<Option<String>, WasmError> {
            let state = PackageHostState {
                limits: TrackingLimits::new(
                    self.config.max_memory_bytes.min(64 * 1024 * 1024),
                    self.config.max_table_elements,
                ),
                request_id: "describe".into(),
                spool: PathBuf::new(),
                max_input_bytes: 0,
                max_output_bytes: 0,
                max_output_count: 0,
                max_tool_calls: 0,
                tool_calls: 0,
                max_batch_size: 0,
                max_batch_concurrency: 1,
                total_output_bytes: 0,
                previews_enabled: false,
                event_budget: EventBudget::disabled(),
                cancel_flag: Arc::new(AtomicBool::new(false)),
                timed_out: Arc::new(AtomicBool::new(false)),
                allowed_inputs: StagedInputs::empty(),
                granted_inputs: BTreeMap::new(),
                outputs: Vec::new(),
                emitted_outputs: Vec::new(),
                sink: Box::new(NullEventSink),
                backend: Box::new(UnavailablePackageBackend),
                artifacts: ArtifactTable::new(),
                media: MediaHandleTable::new(),
            };
            let mut store = Store::new(&self.engine, state);
            store.limiter(|s| &mut s.limits);
            store
                .set_fuel(self.config.max_fuel.min(100_000_000))
                .map_err(|e| WasmError::Instantiate(format!("set_fuel: {e}")))?;
            store.set_epoch_deadline(1);
            store.epoch_deadline_callback(|_| Ok(UpdateDeadline::Continue(1)));

            let instance = self
                .instance_pre
                .instantiate(&mut store)
                .map_err(|e| classify_error(&store.data().limits, e, false, false))?;
            let Ok(func) = instance.get_typed_func::<(), (String,)>(&mut store, "describe") else {
                return Ok(None);
            };
            let (doc,) = func
                .call(&mut store, ())
                .map_err(|e| classify_error(&store.data().limits, e, false, false))?;
            Ok(Some(doc))
        }

        /// Execute `invoke(entrypoint, request-json)` inside a fresh, isolated `wasmtime::Store`.
        pub fn invoke(
            &self,
            ctx: PackageInvokeContext,
            sink: Box<dyn EventSink>,
            backend: Box<dyn PackageHostBackend>,
        ) -> Result<PackageInvokeResult, WasmError> {
            if ctx.cancel.is_cancelled() {
                return Err(WasmError::Cancelled);
            }
            if ctx.deadline.is_some_and(|dl| Instant::now() >= dl) {
                ctx.timed_out.store(true, Ordering::Release);
                return Err(WasmError::TimedOut);
            }
            let cancel_flag = ctx.cancel.flag();
            let timed_out = Arc::clone(&ctx.timed_out);
            let max_output_bytes = if ctx.max_output_bytes > 0 {
                ctx.max_output_bytes.min(self.config.max_output_bytes)
            } else {
                self.config.max_output_bytes
            };
            let state = PackageHostState {
                limits: TrackingLimits::new(
                    self.config.max_memory_bytes,
                    self.config.max_table_elements,
                ),
                request_id: ctx.request_id,
                spool: ctx.spool,
                max_input_bytes: self.config.max_input_bytes,
                max_output_bytes,
                max_output_count: self.config.max_output_count,
                max_tool_calls: self.config.max_tool_calls,
                tool_calls: 0,
                max_batch_size: self.config.max_batch_size,
                max_batch_concurrency: self.config.max_batch_concurrency.max(1),
                total_output_bytes: 0,
                previews_enabled: ctx.previews_enabled,
                event_budget: EventBudget::from_config(&self.config),
                cancel_flag: Arc::clone(&cancel_flag),
                timed_out: Arc::clone(&timed_out),
                allowed_inputs: ctx.allowed_inputs,
                granted_inputs: BTreeMap::new(),
                outputs: Vec::new(),
                emitted_outputs: Vec::new(),
                sink,
                backend,
                artifacts: ArtifactTable::new(),
                media: MediaHandleTable::new(),
            };
            let mut store = Store::new(&self.engine, state);
            store.limiter(|s| &mut s.limits);
            store
                .set_fuel(self.config.max_fuel)
                .map_err(|e| WasmError::Instantiate(format!("set_fuel: {e}")))?;
            store.set_epoch_deadline(1);
            let cb_cancel = Arc::clone(&cancel_flag);
            let cb_timed_out = Arc::clone(&timed_out);
            let cb_deadline = ctx.deadline;
            store.epoch_deadline_callback(move |_| {
                if cb_cancel.load(Ordering::Acquire) {
                    return Ok(UpdateDeadline::Interrupt);
                }
                if cb_timed_out.load(Ordering::Acquire)
                    || cb_deadline.is_some_and(|dl| Instant::now() >= dl)
                {
                    cb_timed_out.store(true, Ordering::Release);
                    return Ok(UpdateDeadline::Interrupt);
                }
                Ok(UpdateDeadline::Continue(1))
            });

            let _watchdog = WatchdogGuard::spawn(
                self.engine.clone(),
                ctx.cancel,
                Arc::clone(&timed_out),
                ctx.deadline,
                self.config.epoch_poll_interval,
                ctx.on_timeout,
            )?;

            let instance = self.instance_pre.instantiate(&mut store).map_err(|e| {
                classify_error(
                    &store.data().limits,
                    e,
                    cancel_flag.load(Ordering::Acquire),
                    timed_out.load(Ordering::Acquire),
                )
            })?;
            let guest = bindings::Guest::new(&mut store, &instance)
                .map_err(|e| WasmError::Instantiate(format!("{e}")))?;

            let call_res = guest.call_invoke(&mut store, &ctx.entrypoint, &ctx.request_json);
            let cancelled = cancel_flag.load(Ordering::Acquire);
            let expired = timed_out.load(Ordering::Acquire)
                || ctx.deadline.is_some_and(|dl| Instant::now() >= dl);
            drop(_watchdog);

            if cancelled {
                return Err(WasmError::Cancelled);
            }
            if expired {
                return Err(WasmError::TimedOut);
            }
            let guest_result = call_res
                .map_err(|e| classify_error(&store.data().limits, e, cancelled, expired))?;
            let response_json = guest_result.map_err(|err| WasmError::GuestError {
                code: err.code,
                message: err.message,
                retryable: err.retryable,
            })?;
            if response_json.len() > self.config.max_result_json_bytes {
                return Err(WasmError::OutputLimitExceeded(format!(
                    "invoke response JSON size {} bytes exceeds {} byte limit",
                    response_json.len(),
                    self.config.max_result_json_bytes
                )));
            }
            let remaining_fuel = store.get_fuel().unwrap_or(0);
            let fuel_consumed = self.config.max_fuel.saturating_sub(remaining_fuel);
            let outputs = std::mem::take(&mut store.data_mut().outputs);
            let emitted_outputs = std::mem::take(&mut store.data_mut().emitted_outputs);

            Ok(PackageInvokeResult {
                response_json,
                outputs,
                emitted_outputs,
                fuel_consumed,
            })
        }
    }
}

#[cfg(not(feature = "wasm"))]
mod runtime {
    use super::*;

    pub struct CompiledPackage {
        sha256: String,
        size_bytes: u64,
        config: WasmSandboxConfig,
    }

    impl CompiledPackage {
        pub fn from_bytes(
            bytes: &[u8],
            expected_sha256: Option<&str>,
            config: WasmSandboxConfig,
        ) -> Result<Self, WasmError> {
            let _ = validate_wasm_bytes(bytes, expected_sha256)?;
            let _ = config;
            Err(WasmError::Disabled)
        }

        pub fn from_file(
            path: &Path,
            expected_sha256: Option<&str>,
            config: WasmSandboxConfig,
        ) -> Result<Self, WasmError> {
            let bytes = read_wasm_file_bounded(path)?;
            Self::from_bytes(&bytes, expected_sha256, config)
        }

        pub fn sha256(&self) -> &str {
            &self.sha256
        }

        pub fn size_bytes(&self) -> u64 {
            self.size_bytes
        }

        pub fn config(&self) -> &WasmSandboxConfig {
            &self.config
        }

        pub fn describe(&self) -> Result<Option<String>, WasmError> {
            Err(WasmError::Disabled)
        }

        pub fn invoke(
            &self,
            _ctx: PackageInvokeContext,
            _sink: Box<dyn EventSink>,
            _backend: Box<dyn PackageHostBackend>,
        ) -> Result<PackageInvokeResult, WasmError> {
            Err(WasmError::Disabled)
        }
    }
}

pub use runtime::CompiledPackage;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_spool_output_checked_refuses_empty_parent_path() {
        let err = write_spool_output_checked(Path::new("image-0"), b"abc")
            .expect_err("relative/empty parent spool path must be refused");
        assert!(err.contains("non-empty parent"), "got: {err}");
    }
}
