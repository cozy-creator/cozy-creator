//! Sandboxed `.wasm` plugin host (`cozy:plugin@0.2.0` + `cozy:media/ops@0.2.0`).

#[cfg(feature = "wasm")]
use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
#[cfg(feature = "wasm")]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[cfg(feature = "wasm")]
use base64::Engine as _;
use executor_api::{Output, StagedInputs};
use platform::durable;

use crate::workflow::{LlmRequest, LlmResponse};
#[cfg(feature = "wasm")]
use crate::{
    EventBudget, LogLevel, MAX_ARTIFACT_HANDLES, MAX_LOG_BYTES, MAX_PREVIEW_BYTES,
    MAX_PROGRESS_STR_BYTES, MediaHandleTable, truncate_utf8_slice, validate_mime,
    validate_output_name,
};
use crate::{
    CancelSignal, HostError, WasmError, WasmSandboxConfig, read_wasm_file_bounded,
    validate_wasm_bytes,
};

/// Live events emitted by a guest plugin via `progress`, `log`, and `report-preview`.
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

/// Host sink receiving progress, log, and preview events during a Wasm plugin invocation.
pub trait EventSink: Send {
    fn on_event(&mut self, event: WasmHostEvent);
}

/// No-op event sink used for offline `describe()` calls or silent invocations.
pub struct NullEventSink;
impl EventSink for NullEventSink {
    fn on_event(&mut self, _event: WasmHostEvent) {}
}

/// Zero-copy shared or inline byte backing granted to a Wasm plugin from a child call (`cl-1495`).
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

/// One child media artifact granted into a Wasm plugin's readable inputs (`cl-1495`).
#[derive(Clone, Debug)]
pub struct GrantedInput {
    pub handle: String,
    pub bytes: GrantedBytes,
}

/// Result of a host `call` verb including any child media `ByteGrant`s (`cl-1495`).
#[derive(Clone, Debug)]
pub struct CallOutcome {
    pub response_json: String,
    pub grants: Vec<GrantedInput>,
}

/// Host backend implementing `cozy:plugin/host@0.2.0` `call` and `llm-ask` verbs.
pub trait PluginHostBackend: Send {
    /// Delegate a sub-call to another Cozy package function (`call(function, request-json)`).
    fn call(&mut self, function: &str, request_json: &str) -> Result<String, HostError>;

    /// Delegate a sub-call and also return any zero-copy / inline media [`GrantedInput`]s
    /// attached to the child's response (`cl-1495`).
    fn call_with_grants(
        &mut self,
        function: &str,
        request_json: &str,
    ) -> Result<CallOutcome, HostError> {
        let response_json = self.call(function, request_json)?;
        Ok(CallOutcome {
            response_json,
            grants: Vec::new(),
        })
    }

    /// Ask a local Cozy LLM/VLM model a single-turn question (`llm-ask`).
    fn llm_ask(&mut self, req: LlmRequest) -> Result<LlmResponse, HostError> {
        let target = req.target();
        let result = self.call(&target, &req.ask_input()?)?;
        Ok(LlmResponse::from_result(target, result))
    }
}

/// Default plugin backend refusing `call` and `llm-ask` when no Engine/broker callback is attached.
pub struct UnavailablePluginBackend;
impl PluginHostBackend for UnavailablePluginBackend {
    fn call(&mut self, function: &str, _request_json: &str) -> Result<String, HostError> {
        Err(HostError::new(
            "builtin_unavailable",
            format!("call({function:?}) requires an attached Engine/Strassen dispatcher"),
            false,
        ))
    }
}

/// Per-invocation context passed into [`CompiledPlugin::invoke`].
pub struct PluginInvokeContext {
    pub request_id: String,
    pub entrypoint: String,
    pub request_json: String,
    pub spool: PathBuf,
    pub max_output_bytes: u64,
    pub allowed_inputs: StagedInputs,
    pub cancel: CancelSignal,
    pub deadline: Option<Instant>,
    /// Whether live previews were explicitly enabled/requested for this invocation.
    /// When `false`, `report-preview` drops frames at the host boundary without queuing.
    pub previews_enabled: bool,
}

/// Successful outcome of a single Wasm plugin invocation.
#[derive(Clone, Debug)]
pub struct PluginInvokeResult {
    pub response_json: String,
    pub outputs: Vec<Output>,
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
fn read_regular_file_bounded(path: &Path, max_bytes: usize, label: &str) -> Result<Vec<u8>, HostError> {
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
            world: "cozy:plugin/plugin@0.2.0",
        });
    }

    use bindings::cozy::media::ops as wit_media;
    use bindings::cozy::plugin::host as wit_host;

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

    enum PluginArtifactBacking {
        SpoolFile(PathBuf),
        InMemory(Vec<u8>),
    }

    struct PluginArtifactEntry {
        id: String,
        media_type: String,
        backing: PluginArtifactBacking,
    }

    struct PluginArtifactTable {
        next_rep: u32,
        entries: BTreeMap<u32, PluginArtifactEntry>,
    }

    impl PluginArtifactTable {
        fn new() -> Self {
            Self {
                next_rep: 1,
                entries: BTreeMap::new(),
            }
        }

        fn insert(
            &mut self,
            id: String,
            media_type: String,
            backing: PluginArtifactBacking,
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
            self.entries.insert(
                rep,
                PluginArtifactEntry {
                    id,
                    media_type,
                    backing,
                },
            );
            Ok(Resource::new_own(rep))
        }

        fn get(&self, rep: u32) -> Option<&PluginArtifactEntry> {
            self.entries.get(&rep)
        }

        fn remove(&mut self, rep: u32) {
            self.entries.remove(&rep);
        }
    }

    struct PluginHostState {
        limits: TrackingLimits,
        request_id: String,
        spool: PathBuf,
        max_input_bytes: usize,
        max_output_bytes: u64,
        max_output_count: usize,
        max_tool_calls: u32,
        tool_calls: u32,
        total_output_bytes: u64,
        previews_enabled: bool,
        event_budget: EventBudget,
        allowed_inputs: StagedInputs,
        granted_inputs: BTreeMap<String, GrantedBytes>,
        outputs: Vec<Output>,
        sink: Box<dyn EventSink>,
        backend: Box<dyn PluginHostBackend>,
        artifacts: PluginArtifactTable,
        media: MediaHandleTable,
    }

    impl wit_host::HostArtifact for PluginHostState {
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
            let entry = self.artifacts.get(rep.rep()).ok_or_else(|| {
                wit_host::Error::from(HostError::invalid_input("unknown artifact handle"))
            })?;
            match &entry.backing {
                PluginArtifactBacking::SpoolFile(path) => {
                    read_regular_file_bounded(path, self.max_input_bytes, &entry.id)
                        .map_err(wit_host::Error::from)
                }
                PluginArtifactBacking::InMemory(bytes) => {
                    if bytes.len() > self.max_input_bytes {
                        return Err(HostError::new(
                            "input_limit_exceeded",
                            format!("{} exceeds {} byte limit", entry.id, self.max_input_bytes),
                            false,
                        )
                        .into());
                    }
                    Ok(bytes.clone())
                }
            }
        }

        fn drop(&mut self, rep: Resource<wit_host::Artifact>) -> wasmtime::Result<()> {
            self.artifacts.remove(rep.rep());
            Ok(())
        }
    }

    impl wit_host::Host for PluginHostState {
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

        fn call(
            &mut self,
            function: String,
            request_json: String,
        ) -> Result<String, wit_host::Error> {
            if function.trim().is_empty() {
                return Err(HostError::invalid_input("call function must not be empty").into());
            }
            if self.tool_calls >= self.max_tool_calls {
                return Err(HostError::new(
                    "tool_call_limit_exceeded",
                    format!(
                        "invocation exceeded max {} call sub-calls",
                        self.max_tool_calls
                    ),
                    false,
                )
                .into());
            }
            self.tool_calls += 1;
            let outcome = self
                .backend
                .call_with_grants(function.trim(), &request_json)
                .map_err(wit_host::Error::from)?;
            for grant in outcome.grants {
                if !grant.handle.is_empty() {
                    self.granted_inputs.insert(grant.handle, grant.bytes);
                }
            }
            Ok(outcome.response_json)
        }

        fn llm_ask(
            &mut self,
            req: wit_host::LlmRequest,
        ) -> Result<wit_host::LlmResponse, wit_host::Error> {
            if req.prompt.trim().is_empty() {
                return Err(HostError::invalid_input("llm-ask prompt must not be empty").into());
            }
            if self.tool_calls >= self.max_tool_calls {
                return Err(HostError::new(
                    "tool_call_limit_exceeded",
                    format!(
                        "invocation exceeded max {} call sub-calls",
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

        fn read_input(&mut self, handle: String) -> Result<Vec<u8>, wit_host::Error> {
            if handle.is_empty() || handle.contains("..") || handle.contains('\0') {
                return Err(
                    HostError::invalid_input(format!("invalid input handle: {handle:?}")).into(),
                );
            }
            if let Some(granted) = self.granted_inputs.get(&handle) {
                let slice = granted.as_slice();
                if slice.len() > self.max_input_bytes {
                    return Err(HostError::new(
                        "input_limit_exceeded",
                        format!("input {handle:?} exceeds {} byte limit", self.max_input_bytes),
                        false,
                    )
                    .into());
                }
                return Ok(slice.to_vec());
            }
            let Some(path) = self.allowed_inputs.get(&handle) else {
                return Err(HostError::new(
                    "input_not_found",
                    format!("handle {handle:?} is not allowlisted"),
                    false,
                )
                .into());
            };
            read_regular_file_bounded(path, self.max_input_bytes, &format!("input {handle:?}"))
                .map_err(wit_host::Error::from)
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

        fn write_output(
            &mut self,
            name: String,
            mime: String,
            bytes: Vec<u8>,
        ) -> Result<Resource<wit_host::Artifact>, wit_host::Error> {
            validate_output_name(&name)
                .map_err(|msg| wit_host::Error::from(HostError::invalid_input(msg)))?;
            let kind = validate_mime(&mime)
                .map_err(|msg| wit_host::Error::from(HostError::invalid_input(msg)))?;
            if self.outputs.len() >= self.max_output_count {
                return Err(HostError::new(
                    "output_count_limit_exceeded",
                    format!(
                        "invocation exceeded max {} spool outputs",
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
                (PluginArtifactBacking::InMemory(bytes), Some(encoded))
            } else {
                let spool_file = self.spool.join(format!("{kind}-{idx}"));
                write_spool_output_checked(&spool_file, &bytes)
                    .map_err(|msg| wit_host::Error::from(HostError::new("io_error", msg, false)))?;
                (PluginArtifactBacking::SpoolFile(spool_file), None)
            };
            let handle = self
                .artifacts
                .insert(asset_ref.clone(), media_type.clone(), backing)
                .map_err(wit_host::Error::from)?;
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
    }

    impl wit_media::HostImage for PluginHostState {
        fn drop(&mut self, rep: Resource<wit_media::Image>) -> wasmtime::Result<()> {
            self.media.drop_image(rep.rep());
            Ok(())
        }
    }

    impl wit_media::HostAudio for PluginHostState {
        fn drop(&mut self, rep: Resource<wit_media::Audio>) -> wasmtime::Result<()> {
            self.media.drop_audio(rep.rep());
            Ok(())
        }
    }

    impl wit_media::Host for PluginHostState {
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

    /// Precompiled, link-validated WebAssembly Component Model plugin implementing
    /// `cozy:plugin@0.2.0` with zero WASI capabilities.
    pub struct CompiledPlugin {
        engine: Engine,
        instance_pre: InstancePre<PluginHostState>,
        sha256: String,
        size_bytes: u64,
        config: WasmSandboxConfig,
    }

    impl CompiledPlugin {
        /// Validate, compile, and link-check `.wasm` bytes against `cozy:plugin/plugin@0.2.0`.
        pub fn from_bytes(
            bytes: &[u8],
            expected_sha256: Option<&str>,
            config: WasmSandboxConfig,
        ) -> Result<Self, WasmError> {
            let sha256 = validate_wasm_bytes(bytes, expected_sha256)?;
            let engine = build_sandbox_engine()?;
            let component =
                Component::new(&engine, bytes).map_err(|e| WasmError::Compile(format!("{e:#}")))?;

            let mut linker: Linker<PluginHostState> = Linker::new(&engine);
            bindings::Plugin::add_to_linker::<_, wasmtime::component::HasSelf<_>>(
                &mut linker,
                |state| state,
            )
            .map_err(|e| WasmError::Instantiate(format!("plugin linker setup: {e}")))?;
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

        /// Load, verify, compile, and link-check a `.wasm` plugin component file from disk.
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
            let state = PluginHostState {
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
                total_output_bytes: 0,
                previews_enabled: false,
                event_budget: EventBudget::disabled(),
                allowed_inputs: StagedInputs::empty(),
                granted_inputs: BTreeMap::new(),
                outputs: Vec::new(),
                sink: Box::new(NullEventSink),
                backend: Box::new(UnavailablePluginBackend),
                artifacts: PluginArtifactTable::new(),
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
            ctx: PluginInvokeContext,
            sink: Box<dyn EventSink>,
            backend: Box<dyn PluginHostBackend>,
        ) -> Result<PluginInvokeResult, WasmError> {
            if ctx.cancel.is_cancelled() {
                return Err(WasmError::Cancelled);
            }
            if ctx.deadline.is_some_and(|dl| Instant::now() >= dl) {
                return Err(WasmError::TimedOut);
            }
            let cancel_flag = ctx.cancel.flag();
            let timed_out = Arc::new(AtomicBool::new(false));
            let max_output_bytes = if ctx.max_output_bytes > 0 {
                ctx.max_output_bytes.min(self.config.max_output_bytes)
            } else {
                self.config.max_output_bytes
            };
            let state = PluginHostState {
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
                total_output_bytes: 0,
                previews_enabled: ctx.previews_enabled,
                event_budget: EventBudget::from_config(&self.config),
                allowed_inputs: ctx.allowed_inputs,
                granted_inputs: BTreeMap::new(),
                outputs: Vec::new(),
                sink,
                backend,
                artifacts: PluginArtifactTable::new(),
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
                None,
            )?;

            let instance = self.instance_pre.instantiate(&mut store).map_err(|e| {
                classify_error(
                    &store.data().limits,
                    e,
                    cancel_flag.load(Ordering::Acquire),
                    timed_out.load(Ordering::Acquire),
                )
            })?;
            let plugin = bindings::Plugin::new(&mut store, &instance)
                .map_err(|e| WasmError::Instantiate(format!("{e}")))?;

            let call_res = plugin.call_invoke(&mut store, &ctx.entrypoint, &ctx.request_json);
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

            Ok(PluginInvokeResult {
                response_json,
                outputs,
                fuel_consumed,
            })
        }
    }
}

#[cfg(not(feature = "wasm"))]
mod runtime {
    use super::*;

    pub struct CompiledPlugin {
        sha256: String,
        size_bytes: u64,
        config: WasmSandboxConfig,
    }

    impl CompiledPlugin {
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
            _ctx: PluginInvokeContext,
            _sink: Box<dyn EventSink>,
            _backend: Box<dyn PluginHostBackend>,
        ) -> Result<PluginInvokeResult, WasmError> {
            Err(WasmError::Disabled)
        }
    }
}

pub use runtime::CompiledPlugin;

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
