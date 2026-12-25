//! `wasm32-wasip2` Component Model bindings against `crates/cozy-wasm-host/wit/`
//! (`cozy:package/guest@0.3.0` + `cozy:media/ops@0.2.0`).

use std::future::Future;
use std::pin::pin;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};

use serde_json::Value;

use crate::artifact::ScopedArtifact;
use crate::ctx::CallOutput;
use crate::error::CozyError;
use crate::types::{
    CallSpec, LlmRequest, LlmResponse, LogLevel, normalize_target, validate_memo_key,
};

#[allow(unreachable_pub)]
pub mod wit {
    wit_bindgen::generate!({
        path: "../cozy-wasm-host/wit",
        world: "cozy:%package/guest@0.3.0",
        pub_export_macro: true,
        generate_all,
        default_bindings_module: "cozy_sdk::wasm::wit",
    });
}

use wit::cozy::package::host as wit_host;

/// Owned WIT `cozy:package/host@0.3.0.artifact` resource handle wrapped by [`ScopedArtifact`].
pub(crate) struct WasmArtifact {
    resource: wit_host::Artifact,
}

impl WasmArtifact {
    pub(crate) fn id(&self) -> String {
        self.resource.id()
    }

    pub(crate) fn media_type(&self) -> String {
        self.resource.media_type()
    }

    pub(crate) fn read_bytes(&self) -> Result<Vec<u8>, CozyError> {
        self.resource.read_bytes().map_err(from_wit_error)
    }

    pub(crate) fn as_wit(&self) -> &wit_host::Artifact {
        &self.resource
    }
}

fn from_wit_error(err: wit_host::Error) -> CozyError {
    CozyError::Host {
        code: err.code,
        message: err.message,
        retryable: err.retryable,
    }
}

/// Convert a [`CozyError`] into the `cozy:package/host@0.3.0.error` record for guest exports.
pub fn to_wit_error(err: CozyError) -> wit_host::Error {
    wit_host::Error {
        code: err.code().to_owned(),
        message: err.to_string(),
        retryable: err.is_retryable(),
    }
}

fn to_wit_log_level(level: LogLevel) -> wit_host::LogLevel {
    match level {
        LogLevel::Debug => wit_host::LogLevel::Debug,
        LogLevel::Info => wit_host::LogLevel::Info,
        LogLevel::Warn => wit_host::LogLevel::Warn,
        LogLevel::Error => wit_host::LogLevel::Error,
    }
}

fn to_wit_call_spec(spec: CallSpec) -> Result<wit_host::CallSpec, CozyError> {
    let target = normalize_target(&spec.target)?;
    if let Some(ref key) = spec.memo_key {
        validate_memo_key(key)?;
    }
    let input_json = serde_json::to_string(&spec.input)?;
    Ok(wit_host::CallSpec {
        target,
        input_json,
        memo_key: spec.memo_key,
    })
}

fn from_wit_call_output(out: wit_host::CallOutput) -> Result<CallOutput, CozyError> {
    let result: Value = if out.result_json.trim().is_empty() {
        Value::Null
    } else {
        serde_json::from_str(&out.result_json)?
    };
    let artifacts = out
        .artifacts
        .into_iter()
        .map(|resource| ScopedArtifact::new_wasm(WasmArtifact { resource }))
        .collect();
    Ok(CallOutput {
        result,
        artifacts,
        run_id: None,
        streamed_text: String::new(),
    })
}

/// Zero-unsafe single-poll executor driving `async fn` packages inside synchronous WIT `invoke()`.
///
/// On `wasm32`, every `CozyCtx` host import resolves synchronously, so guest futures complete on
/// the first poll without any runtime thread pool or `unsafe` waker code.
struct NoopWaker;

impl Wake for NoopWaker {
    fn wake(self: Arc<Self>) {}
}

/// Drive a `wasm32` package future to completion synchronously without `unsafe` code.
pub fn block_on_ready<F: Future>(fut: F) -> Result<F::Output, CozyError> {
    let waker = Waker::from(Arc::new(NoopWaker));
    let mut cx = Context::from_waker(&waker);
    let mut pinned = pin!(fut);
    match pinned.as_mut().poll(&mut cx) {
        Poll::Ready(val) => Ok(val),
        Poll::Pending => Err(CozyError::host(
            "async_pending_in_wasm",
            "wasm32 package yielded Pending; use CozyCtx::join_all for parallel fan-out",
            false,
        )),
    }
}

/// Synchronous `cozy:package/host@0.3.0` backend used on `wasm32` targets.
#[derive(Clone, Copy, Default)]
pub(crate) struct WasmBackend;

impl WasmBackend {
    pub(crate) fn call(&self, spec: CallSpec) -> Result<CallOutput, CozyError> {
        let wit_spec = to_wit_call_spec(spec)?;
        let out = wit_host::call(&wit_spec).map_err(from_wit_error)?;
        from_wit_call_output(out)
    }

    pub(crate) fn call_batch(
        &self,
        specs: Vec<CallSpec>,
    ) -> Result<Vec<Result<CallOutput, CozyError>>, CozyError> {
        if specs.is_empty() {
            return Ok(Vec::new());
        }
        let mut wit_specs = Vec::with_capacity(specs.len());
        for spec in specs {
            wit_specs.push(to_wit_call_spec(spec)?);
        }
        let batch = wit_host::call_batch(&wit_specs).map_err(from_wit_error)?;
        Ok(batch
            .into_iter()
            .map(|item| match item {
                Ok(out) => from_wit_call_output(out),
                Err(err) => Err(from_wit_error(err)),
            })
            .collect())
    }

    pub(crate) fn llm_ask(&self, req: LlmRequest) -> Result<LlmResponse, CozyError> {
        let mut images = Vec::with_capacity(req.images.len());
        for media in req.images {
            match media {
                crate::types::MediaInput::Ref(r) => images.push(r),
                crate::types::MediaInput::LocalFile(p) => {
                    return Err(CozyError::validation(
                        "local_file_unsupported_in_wasm",
                        format!(
                            "cannot open local file {} inside sandboxed wasm32 package; pass a run input or artifact handle",
                            p.display()
                        ),
                    ));
                }
            }
        }
        let json_schema = match req.json_schema {
            Some(val) => Some(serde_json::to_string(&val)?),
            None => None,
        };
        let wit_req = wit_host::LlmRequest {
            model: req.model,
            system: req.system,
            prompt: req.prompt,
            images,
            max_tokens: req.max_tokens,
            temperature: req.temperature,
            json_schema,
        };
        let resp = wit_host::llm_ask(&wit_req).map_err(from_wit_error)?;
        Ok(LlmResponse {
            text: resp.text,
            model: resp.model,
            finish_reason: resp.finish_reason,
        })
    }

    pub(crate) fn memo_get(&self, key: &str) -> Result<Option<Vec<u8>>, CozyError> {
        validate_memo_key(key)?;
        wit_host::memo_get(key).map_err(from_wit_error)
    }

    pub(crate) fn memo_put(&self, key: &str, value: &[u8]) -> Result<(), CozyError> {
        validate_memo_key(key)?;
        wit_host::memo_put(key, value).map_err(from_wit_error)
    }

    pub(crate) fn get_input(&self, name: &str) -> Option<ScopedArtifact> {
        wit_host::get_input(name).map(|resource| ScopedArtifact::new_wasm(WasmArtifact { resource }))
    }

    pub(crate) fn write_output(
        &self,
        name: &str,
        mime: &str,
        bytes: &[u8],
    ) -> Result<ScopedArtifact, CozyError> {
        let resource = wit_host::write_output(name, mime, bytes).map_err(from_wit_error)?;
        Ok(ScopedArtifact::new_wasm(WasmArtifact { resource }))
    }

    pub(crate) fn emit_output(&self, name: &str, art: &mut ScopedArtifact) -> Result<(), CozyError> {
        let handle = art.wasm_handle().ok_or_else(|| {
            CozyError::validation("artifact_taken", "artifact handle has already been taken")
        })?;
        wit_host::emit_output(name, handle.as_wit()).map_err(from_wit_error)?;
        art.persist();
        Ok(())
    }

    pub(crate) fn progress(&self, stage: &str, fraction: Option<f32>, detail: Option<&str>) {
        wit_host::progress(stage, fraction, detail);
    }

    pub(crate) fn log(&self, level: LogLevel, msg: &str) {
        wit_host::log(to_wit_log_level(level), msg);
    }

    pub(crate) fn report_preview(&self, mime: &str, bytes: &[u8]) -> Result<(), CozyError> {
        wit_host::report_preview(mime, bytes).map_err(from_wit_error)
    }

    pub(crate) fn discover(&self, query: &Value) -> Result<Value, CozyError> {
        let query_json = serde_json::to_string(query)?;
        let raw = wit_host::discover(&query_json).map_err(from_wit_error)?;
        Ok(serde_json::from_str(&raw)?)
    }

    pub(crate) fn guide(&self, model: &str) -> Result<Value, CozyError> {
        let raw = wit_host::guide(model).map_err(from_wit_error)?;
        Ok(serde_json::from_str(&raw)?)
    }
}

/// Export one or more `async fn(&CozyCtx, Params) -> Result<Output, CozyError>` handlers as a
/// `cozy:package@0.3.0` Component Model package when compiling for `wasm32`.
///
/// Supports both single-entrypoint default `"run"` packages and multi-entrypoint dispatch:
/// ```ignore
/// // Single entrypoint (handles `"run"` or empty entrypoint):
/// cozy_sdk::export_package!(run_hero_shot);
///
/// // Multi-entrypoint dispatch:
/// cozy_sdk::export_package! {
///     "generate" => handle_generate,
///     "upscale" => handle_upscale,
/// }
/// ```
#[macro_export]
macro_rules! export_package {
    ($handler:path) => {
        struct __CozyExportedPackage;

        impl $crate::wasm::wit::Guest for __CozyExportedPackage {
            fn invoke(
                entrypoint: ::std::string::String,
                request_json: ::std::string::String,
            ) -> ::std::result::Result<::std::string::String, $crate::wasm::wit::Error> {
                let ep = entrypoint.trim();
                if !ep.is_empty() && ep != "run" {
                    return ::std::result::Result::Err($crate::wasm::to_wit_error(
                        $crate::CozyError::validation(
                            "unknown_entrypoint",
                            format!("unknown package entrypoint {ep:?} (expected \"run\")"),
                        ),
                    ));
                }
                let ctx = $crate::CozyCtx::from_wasm_host();
                let params = ::serde_json::from_str(&request_json)
                    .map_err(|e| $crate::wasm::to_wit_error($crate::CozyError::Json(e)))?;
                let result = $crate::wasm::block_on_ready($handler(&ctx, params))
                    .map_err($crate::wasm::to_wit_error)?
                    .map_err($crate::wasm::to_wit_error)?;
                ::serde_json::to_string(&result)
                    .map_err(|e| $crate::wasm::to_wit_error($crate::CozyError::Json(e)))
            }
        }

        $crate::wasm::wit::export!(__CozyExportedPackage with_types_in $crate::wasm::wit);
    };
    ($($name:literal => $handler:path),+ $(,)?) => {
        struct __CozyExportedPackage;

        impl $crate::wasm::wit::Guest for __CozyExportedPackage {
            fn invoke(
                entrypoint: ::std::string::String,
                request_json: ::std::string::String,
            ) -> ::std::result::Result<::std::string::String, $crate::wasm::wit::Error> {
                let ctx = $crate::CozyCtx::from_wasm_host();
                match entrypoint.trim() {
                    $(
                        $name => {
                            let params = ::serde_json::from_str(&request_json)
                                .map_err(|e| $crate::wasm::to_wit_error($crate::CozyError::Json(e)))?;
                            let result = $crate::wasm::block_on_ready($handler(&ctx, params))
                                .map_err($crate::wasm::to_wit_error)?
                                .map_err($crate::wasm::to_wit_error)?;
                            ::serde_json::to_string(&result)
                                .map_err(|e| $crate::wasm::to_wit_error($crate::CozyError::Json(e)))
                        }
                    )+
                    other => ::std::result::Result::Err($crate::wasm::to_wit_error(
                        $crate::CozyError::validation(
                            "unknown_entrypoint",
                            format!("unknown package entrypoint {other:?}"),
                        ),
                    )),
                }
            }
        }

        $crate::wasm::wit::export!(__CozyExportedPackage with_types_in $crate::wasm::wit);
    };
}
