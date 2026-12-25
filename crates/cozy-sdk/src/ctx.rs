//! Unified dual-target [`CozyCtx`], [`CallOutput`], [`LlmClient`], and [`RunsClient`].

#[cfg(not(target_arch = "wasm32"))]
use std::collections::BTreeMap;
use std::future::Future;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Arc;

use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::Value;

use crate::artifact::ScopedArtifact;
use crate::error::CozyError;
use crate::models::CozyModels;
#[cfg(not(target_arch = "wasm32"))]
use crate::native::{ClientConfig, NativeBackend};
use crate::types::{
    CallSpec, LlmRequest, LlmResponse, LogLevel, ModelRequest, answer, extract_text_result,
    parse_typed_json,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::types::{ArtifactRef, MediaInput, RunEvent, RunList, RunState};

/// Result of a completed Cozy tool invocation, owning RAII [`ScopedArtifact`] output handles.
#[derive(Debug)]
pub struct CallOutput {
    pub result: Value,
    pub artifacts: Vec<ScopedArtifact>,
    pub run_id: Option<String>,
    pub streamed_text: String,
}

impl CallOutput {
    /// Borrow the primary output artifact, returning an error when the run produced none.
    pub fn artifact(&self) -> Result<&ScopedArtifact, CozyError> {
        self.artifacts.first().ok_or_else(|| {
            CozyError::validation("output_not_found", "tool call produced no output artifacts")
        })
    }

    /// Take ownership of the primary output [`ScopedArtifact`] (dropping any remaining artifacts).
    pub fn into_artifact(mut self) -> Result<ScopedArtifact, CozyError> {
        if self.artifacts.is_empty() {
            return Err(CozyError::validation(
                "output_not_found",
                "tool call produced no output artifacts",
            ));
        }
        Ok(self.artifacts.remove(0))
    }

    /// Borrow all produced [`ScopedArtifact`] handles.
    pub fn artifacts(&self) -> &[ScopedArtifact] {
        &self.artifacts
    }

    /// Take ownership of all produced [`ScopedArtifact`] handles.
    pub fn into_artifacts(self) -> Vec<ScopedArtifact> {
        self.artifacts
    }

    /// Extract the primary text response if present.
    pub fn text(&self) -> Option<String> {
        extract_text_result(Some(&self.result), &self.streamed_text)
    }

    /// Decode the JSON result payload into `T`.
    pub fn json<T: DeserializeOwned>(&self) -> Result<T, CozyError> {
        if let Some(raw_json) = self.result.get("json") {
            if let Some(s) = raw_json.as_str()
                && !self.result["texts"].is_array()
            {
                return parse_typed_json(s);
            }
            return serde_json::from_value(raw_json.clone()).map_err(CozyError::Json);
        }
        if let Some(s) = answer(&self.result) {
            let parsed = parse_typed_json(s);
            if parsed.is_ok() || !self.result.is_object() {
                return parsed;
            }
        }
        if !self.result.is_null() {
            return serde_json::from_value(self.result.clone()).map_err(CozyError::Json);
        }
        if !self.streamed_text.is_empty() {
            return parse_typed_json(&self.streamed_text);
        }
        Err(CozyError::validation(
            "invalid_json_output",
            "tool call completed without structured JSON output",
        ))
    }
}

/// Unified dual-target package context (`native` HTTP/2 + `wasm32-wasip2` `cozy:package@0.3.0`).
#[derive(Clone)]
pub struct CozyCtx {
    #[cfg(not(target_arch = "wasm32"))]
    backend: Arc<NativeBackend>,
    #[cfg(target_arch = "wasm32")]
    backend: crate::wasm::WasmBackend,
}

impl CozyCtx {
    /// Connect to the running local Calcifer daemon via `COZY_API_URL` or `calcifer.lock.holder`.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn connect() -> Result<Self, CozyError> {
        Self::from_config(ClientConfig::default())
    }

    /// Construct a native HTTP/2 [`CozyCtx`] from an explicit [`ClientConfig`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_config(config: ClientConfig) -> Result<Self, CozyError> {
        Ok(Self {
            backend: NativeBackend::new(config)?,
        })
    }

    /// Construct a `wasm32-wasip2` [`CozyCtx`] bound to `cozy:package/host@0.3.0` imports.
    #[cfg(target_arch = "wasm32")]
    pub fn from_wasm_host() -> Self {
        Self {
            backend: crate::wasm::WasmBackend,
        }
    }

    /// Base HTTP(S) URL of the connected Calcifer daemon (native only).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn base_url(&self) -> &str {
        self.backend.base_url()
    }

    /// Invoke a single Cozy package function (`[org/]package/function`).
    pub async fn call(&self, spec: CallSpec) -> Result<CallOutput, CozyError> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.backend.call(spec).await
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.backend.call(spec)
        }
    }

    /// Invoke a typed request implementing [`ModelRequest`] (generated in [`crate::models`]).
    pub async fn call_model<Req: ModelRequest>(&self, req: &Req) -> Result<CallOutput, CozyError> {
        self.call(req.to_call_spec()?).await
    }

    /// Invoke a typed request with a caller-supplied target string.
    pub async fn call_typed<Req: Serialize>(
        &self,
        target: &str,
        req: &Req,
    ) -> Result<CallOutput, CozyError> {
        self.call(CallSpec::from_typed(target, req)?).await
    }

    /// Parallel fan-out across multiple Cozy tool calls, preserving exact input order.
    ///
    /// - On `wasm32`: lowers directly into a single `cozy:package/host@0.3.0.call-batch` call.
    /// - On native: dispatches concurrently over HTTP/2 up to `max_batch_concurrency`.
    pub async fn join_all<I>(&self, specs: I) -> Result<Vec<Result<CallOutput, CozyError>>, CozyError>
    where
        I: IntoIterator<Item = CallSpec>,
    {
        let specs: Vec<CallSpec> = specs.into_iter().collect();
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.backend.join_all(specs).await
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.backend.call_batch(specs)
        }
    }

    /// Read raw memoized bytes by key (`cozy:package/host@0.3.0.memo-get` on wasm32).
    pub async fn memo_get(&self, key: &str) -> Result<Option<Vec<u8>>, CozyError> {
        self.backend.memo_get(key)
    }

    /// Store raw memoized bytes by key (`cozy:package/host@0.3.0.memo-put` on wasm32).
    pub async fn memo_put(&self, key: &str, value: &[u8]) -> Result<(), CozyError> {
        self.backend.memo_put(key, value)
    }

    /// Memoize a JSON-serializable computation under `key`.
    ///
    /// Returns the cached value immediately on hit without invoking `compute`; on miss,
    /// runs `compute()`, stores the JSON-encoded value under `key`, and returns it.
    pub async fn memo<T, F, Fut>(&self, key: &str, compute: F) -> Result<T, CozyError>
    where
        T: Serialize + DeserializeOwned,
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<T, CozyError>>,
    {
        if let Some(bytes) = self.memo_get(key).await? {
            return serde_json::from_slice(&bytes).map_err(CozyError::Json);
        }
        let value = compute().await?;
        let bytes = serde_json::to_vec(&value)?;
        self.memo_put(key, &bytes).await?;
        Ok(value)
    }

    /// Access Cozy LLM/VLM helpers (`ask`, `ask_json<T>`).
    pub fn llm(&self) -> LlmClient<'_> {
        LlmClient { ctx: self }
    }

    /// Discover models, LoRAs, or tools matching `query`.
    pub async fn discover(&self, query: &Value) -> Result<Value, CozyError> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.backend.discover(query).await
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.backend.discover(query)
        }
    }

    /// Fetch the authoritative prompting/lineage guide JSON for `model`.
    pub async fn guide(&self, model: &str) -> Result<Value, CozyError> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.backend.guide(model).await
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.backend.guide(model)
        }
    }

    /// Acquire a named input artifact handle, if provided.
    pub fn get_input(&self, name: &str) -> Option<ScopedArtifact> {
        self.backend.get_input(name)
    }

    /// Write raw output artifact bytes (`cozy:package/host@0.3.0.write-output` on wasm32).
    pub async fn write_output(
        &self,
        name: &str,
        mime: &str,
        bytes: &[u8],
    ) -> Result<ScopedArtifact, CozyError> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.backend.write_output(name, mime, bytes).await
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.backend.write_output(name, mime, bytes)
        }
    }

    /// Register a named output and persist `art` so dropping it will NOT release it early.
    pub async fn emit_output(&self, name: &str, art: &mut ScopedArtifact) -> Result<(), CozyError> {
        self.backend.emit_output(name, art)
    }

    /// Inspect outputs emitted via [`CozyCtx::emit_output`] during a native run.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn emitted_outputs(&self) -> BTreeMap<String, ArtifactRef> {
        self.backend.emitted_outputs()
    }

    /// Emit a structured progress update (`fraction` in `0.0..=1.0`).
    pub fn progress(&self, stage: &str, fraction: Option<f32>, detail: Option<&str>) {
        self.backend.progress(stage, fraction, detail);
    }

    /// Emit a structured log message.
    pub fn log(&self, level: LogLevel, msg: &str) {
        self.backend.log(level, msg);
    }

    /// Stream an intermediate preview image/frame (`cozy:package/host@0.3.0.report-preview`).
    pub fn report_preview(&self, mime: &str, bytes: &[u8]) -> Result<(), CozyError> {
        self.backend.report_preview(mime, bytes)
    }

    /// Access code-generated typed endpoint helpers for every built-in Cozy model.
    pub fn models(&self) -> CozyModels<'_> {
        CozyModels::new(self)
    }

    /// Access unified `/v1/runs` helpers for launching `.wasm` packages, listing, watching,
    /// canceling runs, and downloading outputs (native HTTP/2 only).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn runs(&self) -> RunsClient<'_> {
        RunsClient {
            backend: &self.backend,
        }
    }

    /// Hint the target machine to prefetch upcoming model weights (`PUT /v1/upcoming`, native only).
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn prefetch(&self, models: &[&str]) -> Result<Value, CozyError> {
        self.backend.prefetch(models).await
    }

    /// Upload a local file to Calcifer and return its content-addressed `sha256:<hex>` digest (native only).
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn upload_file(&self, path: impl AsRef<Path>) -> Result<String, CozyError> {
        self.backend.upload_file(path.as_ref(), None).await
    }
}

/// Scoped LLM/VLM helper accessor returned by [`CozyCtx::llm`].
#[derive(Clone, Copy)]
pub struct LlmClient<'a> {
    ctx: &'a CozyCtx,
}

impl<'a> LlmClient<'a> {
    /// Ask a local Cozy LLM/VLM model a single-turn question.
    pub async fn ask(&self, req: LlmRequest) -> Result<LlmResponse, CozyError> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.ctx.backend.llm_ask(req).await
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.ctx.backend.llm_ask(req)
        }
    }

    /// Ask a local Cozy LLM/VLM model a question and parse the structured JSON response into `T`.
    ///
    /// Automatically strips optional markdown code fences before deserializing into `T`.
    pub async fn ask_json<T: DeserializeOwned>(&self, req: LlmRequest) -> Result<T, CozyError> {
        let resp = self.ask(req).await?;
        parse_typed_json(&resp.text)
    }
}

/// Options for launching a compiled `.wasm` package on `/v1/runs` via [`RunsClient`].
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Debug, Default)]
pub struct LaunchWasmRunOptions {
    /// Logical `.wasm` file name inside the uploaded code tree (defaults to `"package.wasm"`).
    pub name: Option<String>,
    /// Optional entrypoint inside the `.wasm` package (defaults to `"run"` when omitted).
    pub entrypoint: Option<String>,
    /// JSON input object passed to `invoke(entrypoint, request-json)`.
    pub input: BTreeMap<String, Value>,
    /// Optional named input files to upload and attach alongside the run.
    pub files: BTreeMap<String, MediaInput>,
    /// Optional target machine selector (`local`, machine name, `any`, `new:<sku>`).
    pub machine: Option<String>,
}

/// Unified client for Calcifer / Engine `/v1/runs` (including `.wasm` packages).
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
pub struct RunsClient<'a> {
    backend: &'a Arc<NativeBackend>,
}

#[cfg(not(target_arch = "wasm32"))]
impl<'a> RunsClient<'a> {
    /// Validate `\0asm` magic, upload the `.wasm` component tree to `/v1/files`, and submit a
    /// unified run on `POST /v1/runs`.
    pub async fn submit_wasm_bytes(
        &self,
        wasm_bytes: &[u8],
        opts: LaunchWasmRunOptions,
    ) -> Result<RunState, CozyError> {
        self.backend.submit_wasm_run_bytes(wasm_bytes, opts).await
    }

    /// Read a compiled `.wasm` component file from disk and submit it on `POST /v1/runs`.
    pub async fn submit_wasm_file(
        &self,
        path: impl AsRef<Path>,
        mut opts: LaunchWasmRunOptions,
    ) -> Result<RunState, CozyError> {
        let path = path.as_ref();
        let bytes = tokio::fs::read(path)
            .await
            .map_err(|e| CozyError::Io(format!("cannot read package {}: {e}", path.display())))?;
        if opts.name.is_none() {
            opts.name = path
                .file_name()
                .and_then(|s| s.to_str())
                .map(str::to_owned);
        }
        self.submit_wasm_bytes(&bytes, opts).await
    }

    /// List active and recent runs (`GET /v1/runs`).
    pub async fn list(&self, machine: Option<&str>) -> Result<RunList, CozyError> {
        self.backend.list_runs(machine).await
    }

    /// Fetch the current snapshot of run `id` (`GET /v1/runs/{id}`).
    pub async fn get(&self, id: &str) -> Result<RunState, CozyError> {
        self.backend.get_run(id).await
    }

    /// Stream live SSE events for run `id` until completion (`GET /v1/runs/{id}/events`).
    pub async fn watch(
        &self,
        id: &str,
        after: u64,
        on_event: impl FnMut(RunEvent),
    ) -> Result<RunState, CozyError> {
        self.backend.watch_run(id, after, on_event).await
    }

    /// Cancel run `id` (`POST /v1/runs/{id}/cancel`).
    pub async fn cancel(&self, id: &str) -> Result<RunState, CozyError> {
        self.backend.cancel_run(id).await
    }

    /// Download an output's raw bytes (`GET /v1/runs/{id}/outputs/{name}`).
    pub async fn download_output(&self, id: &str, name: &str) -> Result<Vec<u8>, CozyError> {
        self.backend.download_run_output(id, name).await
    }
}
