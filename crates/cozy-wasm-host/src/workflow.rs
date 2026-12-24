//! Detached sandboxed `.wasm` workflow host (`cozy:workflow@0.2.0` + `cozy:media/ops@0.2.0`).

#[cfg(feature = "wasm")]
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
#[cfg(feature = "wasm")]
use std::sync::atomic::Ordering;
use std::time::Instant;

use serde_json::{Map, Value, json};

#[cfg(feature = "wasm")]
use crate::{
    EventBudget, MAX_ARTIFACT_HANDLES, MAX_LOG_BYTES, MAX_MEMO_VALUE_BYTES,
    MAX_PROGRESS_STR_BYTES, MediaHandleTable, truncate_utf8_slice, validate_memo_key,
    validate_output_name,
};
use crate::{
    CancelSignal, HostError, LogLevel, WasmError, WasmSandboxConfig, read_wasm_file_bounded,
    validate_wasm_bytes,
};

/// Metadata describing an artifact exposed to a guest via `resource artifact`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArtifactDescriptor {
    pub id: String,
    pub media_type: String,
}

/// Specification for a single tool call (`cozy:workflow/host@0.2.0.call` / `call-batch`).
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

/// Request to rewrite a prompt for a target model (`rewrite`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RewriteRequest {
    pub prompt: String,
    pub model: String,
    pub dialect: Option<String>,
    pub style: Option<String>,
}

/// Response returned by `rewrite`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RewriteResponse {
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub model: String,
}

/// Host backend implementing `cozy:workflow/host@0.2.0` operations.
pub trait WorkflowHostBackend: Send {
    /// Execute a single Cozy tool call.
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

    /// Ask a local Cozy LLM/VLM model a single-turn question.
    fn llm_ask(&mut self, req: LlmRequest) -> Result<LlmResponse, HostError>;

    /// Rewrite or expand a prompt for the target model using its authoritative prompting guide.
    fn rewrite(&mut self, req: RewriteRequest) -> Result<RewriteResponse, HostError>;

    /// Fetch a memoized value by key from the actor-scoped memo/object store.
    fn memo_get(&mut self, key: &str) -> Result<Option<Vec<u8>>, HostError>;

    /// Store a memoized value by key into the actor-scoped memo/object store.
    fn memo_put(&mut self, key: &str, value: &[u8]) -> Result<(), HostError>;

    /// Look up a named workflow input and return its artifact descriptor.
    fn get_input(&mut self, name: &str) -> Option<ArtifactDescriptor>;

    /// Read raw bytes of a live artifact handle, bounded by `max_bytes`.
    fn read_artifact_bytes(
        &mut self,
        artifact_id: &str,
        max_bytes: usize,
    ) -> Result<Vec<u8>, HostError>;

    /// Register a named workflow output referencing `artifact_id` and return the canonical ref.
    fn emit_output(&mut self, name: &str, artifact_id: &str) -> Result<String, HostError>;

    /// Called automatically when the last guest RAII `artifact` handle for `artifact_id` drops.
    /// Backends use this to release un-emitted intermediate artifact leases early.
    fn on_artifact_dropped(&mut self, _artifact_id: &str, _was_emitted: bool) {}

    /// Emit a structured progress event.
    fn progress(&mut self, stage: String, fraction: Option<f32>, detail: Option<String>);

    /// Emit a structured log event.
    fn log(&mut self, level: LogLevel, msg: String);

    /// Discover models, LoRAs, or tools matching `query_json`.
    fn discover(&mut self, query_json: &str) -> Result<String, HostError>;

    /// Fetch the prompting/lineage guide JSON for `model`.
    fn guide(&mut self, model: &str) -> Result<String, HostError>;
}

/// Per-execution context passed into [`CompiledWorkflow::run`].
pub struct WorkflowRunContext {
    pub workflow_id: String,
    /// Canonical typed JSON object string of workflow parameters (no stringification).
    pub params_json: String,
    pub cancel: CancelSignal,
    pub timed_out: Arc<AtomicBool>,
    pub deadline: Option<Instant>,
    /// Optional hook invoked from the watchdog thread immediately when `deadline` expires
    /// (e.g. to cancel active child runs in Engine).
    pub on_timeout: Option<Box<dyn FnOnce() + Send>>,
}

/// Successful outcome of a detached `.wasm` workflow execution.
#[derive(Clone, Debug)]
pub struct WorkflowRunResult {
    pub response_json: String,
    pub fuel_consumed: u64,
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
            world: "cozy:workflow/workflow@0.2.0",
        });
    }

    use bindings::cozy::media::ops as wit_media;
    use bindings::cozy::workflow::host as wit_host;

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

    struct ArtifactEntry {
        id: String,
        media_type: String,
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

        fn insert(&mut self, desc: ArtifactDescriptor) -> Result<Resource<wit_host::Artifact>, HostError> {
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
            *self.ref_counts.entry(desc.id.clone()).or_insert(0) += 1;
            self.entries.insert(
                rep,
                ArtifactEntry {
                    id: desc.id,
                    media_type: desc.media_type,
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

    struct WorkflowHostState {
        limits: TrackingLimits,
        workflow_id: String,
        params_json: String,
        max_input_bytes: usize,
        max_tool_calls: u32,
        tool_calls: u32,
        max_batch_size: usize,
        max_batch_concurrency: usize,
        max_outputs: usize,
        emitted_outputs: usize,
        event_budget: EventBudget,
        cancel_flag: Arc<AtomicBool>,
        timed_out: Arc<AtomicBool>,
        backend: Box<dyn WorkflowHostBackend>,
        artifacts: ArtifactTable,
        media: MediaHandleTable,
    }

    impl Drop for WorkflowHostState {
        fn drop(&mut self) {
            for (artifact_id, was_emitted) in self.artifacts.drain_all() {
                self.backend.on_artifact_dropped(&artifact_id, was_emitted);
            }
        }
    }

    impl WorkflowHostState {
        fn check_active(&self) -> Result<(), HostError> {
            if self.cancel_flag.load(Ordering::Acquire) {
                return Err(HostError::cancelled());
            }
            if self.timed_out.load(Ordering::Acquire) {
                return Err(HostError::timed_out());
            }
            Ok(())
        }

        fn convert_call_output(
            &mut self,
            output: CallOutput,
        ) -> Result<wit_host::CallOutput, HostError> {
            let mut handles = Vec::with_capacity(output.artifacts.len());
            for desc in output.artifacts {
                match self.artifacts.insert(desc) {
                    Ok(h) => handles.push(h),
                    Err(err) => {
                        for h in handles {
                            if let Some((id, emitted)) = self.artifacts.remove(h.rep()) {
                                self.backend.on_artifact_dropped(&id, emitted);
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

    impl wit_host::HostArtifact for WorkflowHostState {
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
            let id = self
                .artifacts
                .get(rep.rep())
                .map(|e| e.id.clone())
                .ok_or_else(|| {
                    wit_host::Error::from(HostError::invalid_input("unknown artifact handle"))
                })?;
            self.backend
                .read_artifact_bytes(&id, self.max_input_bytes)
                .map_err(wit_host::Error::from)
        }

        fn drop(&mut self, rep: Resource<wit_host::Artifact>) -> wasmtime::Result<()> {
            if let Some((artifact_id, was_emitted)) = self.artifacts.remove(rep.rep()) {
                self.backend.on_artifact_dropped(&artifact_id, was_emitted);
            }
            Ok(())
        }
    }

    impl wit_host::Host for WorkflowHostState {
        fn call(&mut self, spec: wit_host::CallSpec) -> Result<wit_host::CallOutput, wit_host::Error> {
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
                        "workflow exceeded max {} tool calls",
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
            self.convert_call_output(output).map_err(wit_host::Error::from)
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
                        "workflow exceeded max {} tool calls",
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

        fn rewrite(
            &mut self,
            req: wit_host::RewriteRequest,
        ) -> Result<wit_host::RewriteResponse, wit_host::Error> {
            self.check_active().map_err(wit_host::Error::from)?;
            if req.prompt.trim().is_empty() {
                return Err(HostError::invalid_input("rewrite prompt must not be empty").into());
            }
            if req.model.trim().is_empty() {
                return Err(HostError::invalid_input("rewrite model must not be empty").into());
            }
            if self.tool_calls >= self.max_tool_calls {
                return Err(HostError::new(
                    "tool_call_limit_exceeded",
                    format!(
                        "workflow exceeded max {} tool calls",
                        self.max_tool_calls
                    ),
                    false,
                )
                .into());
            }
            self.tool_calls += 1;
            let resp = self
                .backend
                .rewrite(RewriteRequest {
                    prompt: req.prompt,
                    model: req.model.trim().to_owned(),
                    dialect: req.dialect,
                    style: req.style,
                })
                .map_err(wit_host::Error::from)?;
            Ok(wit_host::RewriteResponse {
                prompt: resp.prompt,
                negative_prompt: resp.negative_prompt,
                model: resp.model,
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

        fn params_json(&mut self) -> String {
            self.params_json.clone()
        }

        fn get_input(&mut self, name: String) -> Option<Resource<wit_host::Artifact>> {
            let desc = self.backend.get_input(&name)?;
            self.artifacts.insert(desc).ok()
        }

        fn emit_output(
            &mut self,
            name: String,
            art: Resource<wit_host::Artifact>,
        ) -> Result<(), wit_host::Error> {
            validate_output_name(&name)
                .map_err(|msg| wit_host::Error::from(HostError::invalid_input(msg)))?;
            if self.emitted_outputs >= self.max_outputs {
                return Err(HostError::new(
                    "output_count_limit_exceeded",
                    format!(
                        "workflow exceeded max {} emitted outputs",
                        self.max_outputs
                    ),
                    false,
                )
                .into());
            }
            let artifact_id = self
                .artifacts
                .get(art.rep())
                .map(|e| e.id.clone())
                .ok_or_else(|| {
                    wit_host::Error::from(HostError::invalid_input("unknown artifact handle"))
                })?;
            let canonical_ref = self
                .backend
                .emit_output(&name, &artifact_id)
                .map_err(wit_host::Error::from)?;
            self.artifacts.mark_emitted(&artifact_id);
            if canonical_ref != artifact_id {
                self.artifacts.mark_emitted(&canonical_ref);
            }
            self.emitted_outputs += 1;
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
                .consume_progress(event_bytes, &self.workflow_id)
            {
                return;
            }
            let fraction = fraction
                .filter(|f| f.is_finite())
                .map(|f| f.clamp(0.0, 1.0));
            self.backend.progress(
                stage_slice.to_owned(),
                fraction,
                detail_slice.map(str::to_owned),
            );
        }

        fn log(&mut self, level: wit_host::LogLevel, msg: String) {
            let msg_slice = truncate_utf8_slice(&msg, MAX_LOG_BYTES);
            if !self
                .event_budget
                .consume_log(msg_slice.len(), &self.workflow_id)
            {
                return;
            }
            self.backend.log(level.into(), msg_slice.to_owned());
        }

        fn discover(&mut self, query_json: String) -> Result<String, wit_host::Error> {
            self.backend
                .discover(&query_json)
                .map_err(wit_host::Error::from)
        }

        fn guide(&mut self, model: String) -> Result<String, wit_host::Error> {
            self.backend
                .guide(model.trim())
                .map_err(wit_host::Error::from)
        }
    }

    impl wit_media::HostImage for WorkflowHostState {
        fn drop(&mut self, rep: Resource<wit_media::Image>) -> wasmtime::Result<()> {
            self.media.drop_image(rep.rep());
            Ok(())
        }
    }

    impl wit_media::HostAudio for WorkflowHostState {
        fn drop(&mut self, rep: Resource<wit_media::Audio>) -> wasmtime::Result<()> {
            self.media.drop_audio(rep.rep());
            Ok(())
        }
    }

    impl wit_media::Host for WorkflowHostState {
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

    /// Precompiled, link-validated detached `.wasm` workflow implementing `cozy:workflow@0.2.0`
    /// with zero WASI capabilities.
    pub struct CompiledWorkflow {
        engine: Engine,
        instance_pre: InstancePre<WorkflowHostState>,
        sha256: String,
        size_bytes: u64,
        config: WasmSandboxConfig,
    }

    impl CompiledWorkflow {
        /// Validate, compile, and link-check `.wasm` bytes against `cozy:workflow/workflow@0.2.0`.
        pub fn from_bytes(
            bytes: &[u8],
            expected_sha256: Option<&str>,
            config: WasmSandboxConfig,
        ) -> Result<Self, WasmError> {
            let sha256 = validate_wasm_bytes(bytes, expected_sha256)?;
            let engine = build_sandbox_engine()?;
            let component =
                Component::new(&engine, bytes).map_err(|e| WasmError::Compile(format!("{e:#}")))?;

            let mut linker: Linker<WorkflowHostState> = Linker::new(&engine);
            bindings::Workflow::add_to_linker::<_, wasmtime::component::HasSelf<_>>(
                &mut linker,
                |state| state,
            )
            .map_err(|e| WasmError::Instantiate(format!("workflow linker setup: {e}")))?;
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

        /// Load, verify, compile, and link-check a `.wasm` workflow component file from disk.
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

        /// Execute `run(params-json: string) -> result<string, error>` inside an isolated `Store`.
        pub fn run(
            &self,
            ctx: WorkflowRunContext,
            backend: Box<dyn WorkflowHostBackend>,
        ) -> Result<WorkflowRunResult, WasmError> {
            if ctx.cancel.is_cancelled() {
                return Err(WasmError::Cancelled);
            }
            if ctx.deadline.is_some_and(|dl| Instant::now() >= dl) {
                ctx.timed_out.store(true, Ordering::Release);
                return Err(WasmError::TimedOut);
            }
            let cancel_flag = ctx.cancel.flag();
            let params_for_call = ctx.params_json.clone();
            let state = WorkflowHostState {
                limits: TrackingLimits::new(
                    self.config.max_memory_bytes,
                    self.config.max_table_elements,
                ),
                workflow_id: ctx.workflow_id,
                params_json: ctx.params_json,
                max_input_bytes: self.config.max_input_bytes,
                max_tool_calls: self.config.max_tool_calls,
                tool_calls: 0,
                max_batch_size: self.config.max_batch_size,
                max_batch_concurrency: self.config.max_batch_concurrency.max(1),
                max_outputs: self.config.max_output_count,
                emitted_outputs: 0,
                event_budget: EventBudget::from_config(&self.config),
                cancel_flag: Arc::clone(&cancel_flag),
                timed_out: Arc::clone(&ctx.timed_out),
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
            let cb_timed_out = Arc::clone(&ctx.timed_out);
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
                Arc::clone(&ctx.timed_out),
                ctx.deadline,
                self.config.epoch_poll_interval,
                ctx.on_timeout,
            )?;

            let instance = self.instance_pre.instantiate(&mut store).map_err(|e| {
                classify_error(
                    &store.data().limits,
                    e,
                    cancel_flag.load(Ordering::Acquire),
                    ctx.timed_out.load(Ordering::Acquire),
                )
            })?;
            let wf = bindings::Workflow::new(&mut store, &instance)
                .map_err(|e| WasmError::Instantiate(format!("{e}")))?;

            let call_res = wf.call_run(&mut store, &params_for_call);
            let cancelled = cancel_flag.load(Ordering::Acquire);
            let expired = ctx.timed_out.load(Ordering::Acquire)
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
                    "workflow run() response size {} bytes exceeds {} byte limit",
                    response_json.len(),
                    self.config.max_result_json_bytes
                )));
            }
            let remaining_fuel = store.get_fuel().unwrap_or(0);
            let fuel_consumed = self.config.max_fuel.saturating_sub(remaining_fuel);

            Ok(WorkflowRunResult {
                response_json,
                fuel_consumed,
            })
        }
    }
}

#[cfg(not(feature = "wasm"))]
mod runtime {
    use super::*;

    pub struct CompiledWorkflow {
        sha256: String,
        size_bytes: u64,
        config: WasmSandboxConfig,
    }

    impl CompiledWorkflow {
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

        pub fn run(
            &self,
            _ctx: WorkflowRunContext,
            _backend: Box<dyn WorkflowHostBackend>,
        ) -> Result<WorkflowRunResult, WasmError> {
            Err(WasmError::Disabled)
        }
    }
}

pub use runtime::CompiledWorkflow;
