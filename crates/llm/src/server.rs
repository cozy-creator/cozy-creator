//! `executor-api` IPC server for `cozy-llm`.
//!
//! Speaks TensorD's exact 4-byte big-endian length-prefixed JSON wire seam (`crates/tensord/src/seam.rs`)
//! over cross-platform `platform::ipc` transport (Unix domain sockets on Linux/macOS, overlapped
//! Windows Named Pipes on Windows), making `cozy-llm` a drop-in zero-Python native executor binary.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Instant;

use base64::Engine as _;
use executor_api::{
    Command, Invoke, Load, LoadFacts, Map, PrepareRequest, Release, Start, RESULT_DOCUMENT,
};
#[cfg(any(feature = "llama", test))]
use executor_api::Metrics;
use platform::ipc::{LocalListener, LocalStream};
use platform::process::{Birth, Exact};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tensorfs::sha256::hex_digest;
use tensorfs::store::{Checkpoint, Store};

use crate::allocator::{AccountingBackend, AllocError, AllocatorBridge};
#[cfg(feature = "cuda")]
use crate::allocator::VarenaBackend;
#[cfg(any(feature = "llama", test))]
use crate::engine::GenerationOutput;
use crate::engine::{parse_first_device, peak_host_rss_bytes, EngineConfig};
#[cfg(feature = "llama")]
use crate::engine::live::LlamaEngine;
use crate::ffi::MemoryBreakdown;
use crate::loader::{open_checkpoint_by_id, GgufMetadataPlan};

pub use executor_api::{MAX_FRAME, SEALED_ENV_NAMES, read_frame, write_frame};

/// Normalized LLM generation request extracted during `PrepareRequest` (zero GPU work).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GenerationRequest {
    pub prompt: String,
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u32,
    pub stop: Vec<String>,
}

impl GenerationRequest {
    /// Validate and normalize a request payload during `PrepareRequest`.
    pub fn from_payload(payload: &Value) -> Result<Self, String> {
        let obj = payload
            .as_object()
            .ok_or_else(|| "invoke payload must be a JSON object".to_owned())?;

        let prompt = if let Some(p) = obj.get("prompt").and_then(Value::as_str) {
            p.to_owned()
        } else if let Some(messages) = obj.get("messages").and_then(Value::as_array) {
            format_chat_messages(messages)?
        } else {
            return Err("payload requires string `prompt` or array `messages`".into());
        };

        let max_tokens = match obj.get("max_tokens") {
            None | Some(Value::Null) => 256,
            Some(v) => v
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .filter(|&n| n > 0)
                .ok_or_else(|| "max_tokens must be a positive integer".to_owned())?,
        };
        let temperature = match obj.get("temperature") {
            None | Some(Value::Null) => 0.0,
            Some(v) => {
                let t = v
                    .as_f64()
                    .ok_or_else(|| "temperature must be a number".to_owned())? as f32;
                if !t.is_finite() || t < 0.0 {
                    return Err("temperature must be finite and >= 0".into());
                }
                t
            }
        };
        let top_p = match obj.get("top_p") {
            None | Some(Value::Null) => 1.0,
            Some(v) => {
                let p = v
                    .as_f64()
                    .ok_or_else(|| "top_p must be a number".to_owned())? as f32;
                if !p.is_finite() || p <= 0.0 || p > 1.0 {
                    return Err("top_p must be in (0, 1]".into());
                }
                p
            }
        };
        let seed = match obj.get("seed") {
            None | Some(Value::Null) => 0,
            Some(v) => v
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| "seed must be an unsigned 32-bit integer".to_owned())?,
        };
        let stop = match obj.get("stop") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::String(s)) => vec![s.clone()],
            Some(Value::Array(arr)) => arr
                .iter()
                .map(|v| {
                    v.as_str()
                        .map(str::to_owned)
                        .ok_or_else(|| "stop entries must be strings".to_owned())
                })
                .collect::<Result<Vec<_>, _>>()?,
            Some(_) => return Err("stop must be a string or list of strings".into()),
        };

        Ok(Self {
            prompt,
            max_tokens,
            temperature,
            top_p,
            seed,
            stop,
        })
    }
}

fn format_chat_messages(messages: &[Value]) -> Result<String, String> {
    let mut out = String::new();
    for msg in messages {
        let obj = msg
            .as_object()
            .ok_or_else(|| "each message must be an object".to_owned())?;
        let role = obj
            .get("role")
            .and_then(Value::as_str)
            .ok_or_else(|| "message missing string `role`".to_owned())?;
        let content = obj
            .get("content")
            .and_then(Value::as_str)
            .ok_or_else(|| "message missing string `content`".to_owned())?;
        out.push_str("<|im_start|>");
        out.push_str(role);
        out.push('\n');
        out.push_str(content);
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>assistant\n");
    Ok(out)
}

/// Loaded construction held in memory across requests until `Release` or process exit.
pub struct LoadedConstruction {
    pub snapshot: String,
    pub checkpoint: Checkpoint,
    pub plan: GgufMetadataPlan,
    pub weight_bytes: u64,
    #[cfg(feature = "llama")]
    pub engine: LlamaEngine,
}

#[cfg(test)]
type TestInvokeHook = Box<
    dyn FnMut(
            &GenerationRequest,
            &AtomicBool,
            &mut dyn FnMut(&str) -> io::Result<()>,
        ) -> io::Result<GenerationOutput>
        + Send,
>;

/// Stateful executor handling `executor_api::Command` messages from TensorD.
pub struct ExecutorServer {
    root: PathBuf,
    allocator: Arc<AllocatorBridge>,
    engine_config: EngineConfig,
    #[cfg(all(feature = "cuda", feature = "llama"))]
    use_live_varena: bool,
    #[cfg(feature = "cuda")]
    varena: Option<Arc<VarenaBackend>>,
    #[cfg(all(feature = "cuda", feature = "llama"))]
    installed_cuda_device: Option<i32>,
    devices: String,
    shared: bool,
    constructions: HashMap<String, LoadedConstruction>,
    prepared: HashMap<String, (String, GenerationRequest)>,
    canceled: Arc<Mutex<HashMap<String, Arc<AtomicBool>>>>,
    #[cfg(test)]
    test_invoke_hook: Option<TestInvokeHook>,
}

impl ExecutorServer {
    pub fn new(root: PathBuf, allocator: Arc<AllocatorBridge>) -> Self {
        Self::new_with_config(root, allocator, EngineConfig::default())
    }

    pub fn new_with_config(
        root: PathBuf,
        allocator: Arc<AllocatorBridge>,
        engine_config: EngineConfig,
    ) -> Self {
        Self {
            root,
            allocator,
            engine_config,
            #[cfg(all(feature = "cuda", feature = "llama"))]
            use_live_varena: false,
            #[cfg(feature = "cuda")]
            varena: None,
            #[cfg(all(feature = "cuda", feature = "llama"))]
            installed_cuda_device: None,
            devices: String::new(),
            shared: false,
            constructions: HashMap::new(),
            prepared: HashMap::new(),
            canceled: Arc::new(Mutex::new(HashMap::new())),
            #[cfg(test)]
            test_invoke_hook: None,
        }
    }

    pub fn with_default_allocator(root: PathBuf) -> Self {
        let bridge = AllocatorBridge::new(Arc::new(AccountingBackend::new()), None);
        Self::new(root, bridge)
    }

    /// Create an executor configured for live `varena` + `ggml-cuda` execution when built with
    /// `--features cuda,llama` (falling back to the default allocator on CPU-only builds).
    pub fn with_live_runtime(root: PathBuf, engine_config: EngineConfig) -> Self {
        let bridge = AllocatorBridge::new(Arc::new(AccountingBackend::new()), None);
        #[cfg_attr(not(all(feature = "cuda", feature = "llama")), allow(unused_mut))]
        let mut srv = Self::new_with_config(root, bridge, engine_config);
        #[cfg(all(feature = "cuda", feature = "llama"))]
        {
            srv.use_live_varena = true;
        }
        srv
    }

    pub fn allocator(&self) -> &Arc<AllocatorBridge> {
        &self.allocator
    }

    /// Return a shared handle to the live cancellation map so an out-of-band reader thread can
    /// interrupt an in-flight `Invoke` immediately upon receiving `Command::Cancel`.
    pub fn cancel_registry(&self) -> Arc<Mutex<HashMap<String, Arc<AtomicBool>>>> {
        Arc::clone(&self.canceled)
    }

    /// Explicitly release all loaded models/contexts (strict order: context -> model), verify
    /// `active_allocations == 0`, and uninstall the `varena` allocator from `ggml-cuda`.
    pub fn shutdown(&mut self) -> Result<(), AllocError> {
        // 1. Free every loaded `LlamaEngine` (each `Drop` frees context before model).
        self.constructions.clear();

        // 2. Verify zero live allocations and uninstall from `ggml-cuda`.
        #[cfg(all(feature = "cuda", feature = "llama"))]
        if let Some(device) = self.installed_cuda_device {
            self.allocator.uninstall_from_ggml_cuda(device)?;
            self.installed_cuda_device = None;
        }
        let snap = self.allocator.snapshot();
        if snap.active_allocations > 0 {
            return Err(AllocError::ActiveAllocations {
                device: self.engine_config.main_gpu,
                active: snap.active_allocations,
            });
        }
        Ok(())
    }

    #[cfg(all(feature = "cuda", feature = "llama"))]
    fn ensure_varena_installed(&mut self, device: i32, budget: Option<u64>) -> Result<(), String> {
        if !self.use_live_varena {
            return Ok(());
        }
        if let Some(existing) = self.installed_cuda_device {
            if existing != device {
                return Err(format!(
                    "varena allocator already installed on device {existing}, cannot switch to device {device}"
                ));
            }
            self.allocator.set_budget(budget);
            return Ok(());
        }
        let varena = Arc::new(
            VarenaBackend::open_device_auto(device)
                .map_err(|e| format!("open varena on device {device}: {e}"))?,
        );
        let bridge = AllocatorBridge::new(varena.clone(), budget);
        // MUST install external allocator BEFORE `llama_backend_init()` / first ggml-cuda buffer.
        bridge.install_on_ggml_cuda(device);
        crate::engine::live::init_backend();
        self.allocator = bridge;
        self.varena = Some(varena);
        self.installed_cuda_device = Some(device);
        self.engine_config.main_gpu = device;
        Ok(())
    }

    /// Serve commands from a connected IPC stream until clean EOF or I/O error.
    pub fn serve<S: Read + Write>(&mut self, stream: &mut S) -> io::Result<()> {
        while let Some(raw) = read_frame(&mut *stream)? {
            let cmd = match Command::decode(&raw) {
                Ok(cmd) => cmd,
                Err(err) => {
                    write_frame(&mut *stream, &invalid_command_reply(err))?;
                    continue;
                }
            };
            if let Some(reply) = self.handle(cmd, stream)? {
                write_frame(&mut *stream, &reply)?;
            }
        }
        Ok(())
    }

    /// Serve commands using a dedicated reader thread so out-of-band `Command::Cancel` frames
    /// interrupt an active `Invoke` within one decode token instead of blocking behind generation.
    pub fn serve_split<R: Read + Send + 'static, W: Write>(
        &mut self,
        mut reader: R,
        writer: &mut W,
    ) -> io::Result<()> {
        enum ReaderMsg {
            Command(Command),
            InvalidCommand(String),
            Eof,
            IoError(io::Error),
        }

        let (tx, rx) = mpsc::channel::<ReaderMsg>();
        let cancel_reg = self.cancel_registry();
        let reader_handle = std::thread::Builder::new()
            .name("cozy-llm-ipc-reader".into())
            .spawn(move || loop {
                match read_frame(&mut reader) {
                    Ok(None) => {
                        let _ = tx.send(ReaderMsg::Eof);
                        break;
                    }
                    Ok(Some(raw)) => match Command::decode(&raw) {
                        Ok(Command::Cancel(cancel)) => {
                            mark_cancelled(&cancel_reg, &cancel.request_id);
                            if tx.send(ReaderMsg::Command(Command::Cancel(cancel))).is_err() {
                                break;
                            }
                        }
                        Ok(cmd) => {
                            if tx.send(ReaderMsg::Command(cmd)).is_err() {
                                break;
                            }
                        }
                        Err(err) => {
                            if tx.send(ReaderMsg::InvalidCommand(err)).is_err() {
                                break;
                            }
                        }
                    },
                    Err(err) => {
                        let _ = tx.send(ReaderMsg::IoError(err));
                        break;
                    }
                }
            })?;

        let mut result = Ok(());
        while let Ok(msg) = rx.recv() {
            match msg {
                ReaderMsg::Command(cmd) => match self.handle(cmd, writer) {
                    Ok(Some(reply)) => {
                        if let Err(err) = write_frame(&mut *writer, &reply) {
                            result = Err(err);
                            break;
                        }
                    }
                    Ok(None) => {}
                    Err(err) => {
                        result = Err(err);
                        break;
                    }
                },
                ReaderMsg::InvalidCommand(err) => {
                    if let Err(io_err) = write_frame(&mut *writer, &invalid_command_reply(err)) {
                        result = Err(io_err);
                        break;
                    }
                }
                ReaderMsg::Eof => break,
                ReaderMsg::IoError(err) => {
                    result = Err(err);
                    break;
                }
            }
        }
        drop(rx);
        if result.is_ok() {
            let _ = reader_handle.join();
        }
        result
    }

    /// Serve commands over a connected cross-platform `platform::ipc::LocalStream` (Unix domain
    /// socket on Linux/macOS, overlapped Windows Named Pipe on Windows) with concurrent `Cancel`
    /// reading.
    pub fn serve_ipc(&mut self, mut stream: LocalStream) -> io::Result<()> {
        let reader = stream.try_clone()?;
        let res = self.serve_split(reader, &mut stream);
        if res.is_err() {
            let _ = stream.shutdown(std::net::Shutdown::Both);
        }
        res
    }

    /// Connect to a TensorD / Calcifer listening IPC endpoint (Unix domain socket on Linux/macOS,
    /// Windows Named Pipe via `platform::ipc` on Windows) and serve `executor-api` commands until
    /// clean EOF.
    pub fn serve_connect(&mut self, endpoint: &Path) -> io::Result<()> {
        let stream = connect_local_stream(endpoint)?;
        self.serve_ipc(stream)
    }

    /// Accept one connection from a bound cross-platform `platform::ipc::LocalListener` and serve
    /// `executor-api` commands until clean EOF.
    pub fn serve_listen_once(&mut self, listener: &LocalListener) -> io::Result<()> {
        let own = Birth::own()
            .and_then(|birth| Exact::open(&birth))
            .map_err(io::Error::from)?
            .ok_or_else(|| io::Error::other("failed to open current process handle for IPC accept"))?;
        let Some(stream) = listener.accept_unless(&own).map_err(io::Error::from)? else {
            return Ok(());
        };
        self.serve_ipc(stream)
    }

    /// Bind a standalone cross-platform `platform::ipc::LocalListener` at `endpoint`, accept one
    /// client connection, and serve `executor-api` commands until clean EOF.
    pub fn serve_listen(&mut self, endpoint: &Path) -> io::Result<()> {
        let listener = LocalListener::bind(endpoint).map_err(io::Error::from)?;
        #[cfg(unix)]
        struct SocketCleanup<'a>(&'a Path);
        #[cfg(unix)]
        impl Drop for SocketCleanup<'_> {
            fn drop(&mut self) {
                let _ = fs::remove_file(self.0);
            }
        }
        #[cfg(unix)]
        let _cleanup = SocketCleanup(endpoint);

        self.serve_listen_once(&listener)
    }

    /// Serve commands over a connected Unix domain socket with concurrent `Cancel` reading.
    #[cfg(unix)]
    pub fn serve_unix(&mut self, stream: std::os::unix::net::UnixStream) -> io::Result<()> {
        self.serve_ipc(stream)
    }

    /// Dispatch a single decoded [`Command`]. Out-of-band commands (`Cancel`, `Preview`,
    /// `Release`) return `Ok(None)`.
    pub fn handle<W: Write>(&mut self, cmd: Command, writer: &mut W) -> io::Result<Option<Value>> {
        match cmd {
            Command::Hello => Ok(Some(self.on_hello())),
            Command::Start(start) => Ok(Some(self.on_start(start))),
            Command::Load(load) => Ok(Some(self.on_load(*load))),
            Command::PrepareRequest(req) => Ok(Some(self.on_prepare(req))),
            Command::Cancel(cancel) => {
                self.prepared.remove(&cancel.request_id);
                clear_and_mark_cancelled(&self.canceled, &cancel.request_id);
                Ok(None)
            }
            Command::Invoke(invoke) => Ok(Some(self.on_invoke(*invoke, writer)?)),
            Command::Map(map) => Ok(Some(self.on_map(map))),
            Command::Release(release) => {
                self.on_release(release);
                Ok(None)
            }
            Command::Preview(_) => Ok(None),
            Command::Fork(_) => Ok(Some(json!({
                "reply": "fork",
                "ok": false,
                "code": "capability_unavailable",
                "detail": "cozy-llm is a native Rust executor and does not fork-warm",
                "terminal": "refused",
                "origin": "runtime",
            }))),
        }
    }

    fn memory_snapshot(&self, breakdown: Option<&MemoryBreakdown>) -> Value {
        let snap = self.allocator.snapshot();
        let mut memory = serde_json::Map::new();
        memory.insert(
            "allocator".into(),
            serde_json::to_value(&snap).unwrap_or(Value::Null),
        );
        if let Some(rss) = peak_host_rss_bytes() {
            memory.insert("peak_host_rss_bytes".into(), json!(rss));
        }
        if let Some(breakdown) = breakdown {
            memory.insert(
                "llama_breakdown".into(),
                serde_json::to_value(breakdown).unwrap_or(Value::Null),
            );
        }
        #[cfg(feature = "cuda")]
        if let Some(v) = &self.varena
            && let Some(vt) = v.telemetry_json(self.engine_config.main_gpu)
        {
            memory.insert("varena".into(), vt);
        }
        Value::Object(memory)
    }

    fn on_hello(&self) -> Value {
        let pid = std::process::id();
        let (ppid, pgid) = process_ids(pid);
        let mut sealed = BTreeMap::new();
        for &name in SEALED_ENV_NAMES {
            if let Ok(val) = std::env::var(name) {
                sealed.insert(name.to_owned(), val);
            }
        }
        json!({
            "reply": "hello",
            "ok": true,
            "pid": pid,
            "ppid": ppid,
            "pgid": pgid,
            "runtime_version": format!("cozy-llm/{}", env!("CARGO_PKG_VERSION")),
            "tensorfs_version": tensorfs::VERSION,
            "sealed": sealed,
            "previews": 0,
            "releases": 1,
            "memory": self.memory_snapshot(None),
        })
    }

    fn on_start(&mut self, start: Start) -> Value {
        let t0 = Instant::now();
        self.devices = start.devices;
        self.shared = start.shared;

        let display_min = start.display_limit.iter().copied().filter(|&n| n > 0).min();
        let start_budget = match (start.gpu_memory_limit, display_min) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        let budget = start_budget.or_else(|| self.allocator.snapshot().budget_bytes);

        if self.devices.is_empty() {
            self.engine_config.n_gpu_layers = 0;
        } else {
            self.engine_config.main_gpu = parse_first_device(&self.devices);
        }

        #[cfg(all(feature = "cuda", feature = "llama"))]
        if !start.import_only && !self.devices.is_empty() {
            let device = self.engine_config.main_gpu;
            if let Err(err) = self.ensure_varena_installed(device, budget) {
                return refusal("start", "cuda_init_failed", err);
            }
        } else {
            self.allocator.set_budget(budget);
        }

        #[cfg(not(all(feature = "cuda", feature = "llama")))]
        {
            self.allocator.set_budget(budget);
        }

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        json!({
            "reply": "start",
            "ok": true,
            "stages": [["cozy_llm_init", elapsed_ms]],
        })
    }

    fn on_load(&mut self, load: Load) -> Value {
        if self.constructions.contains_key(&load.construction) {
            return json!({
                "reply": "load",
                "ok": true,
                "reused": true,
                "facts": LoadFacts::default(),
            });
        }
        let t0 = Instant::now();
        let Some(binding) = load.models.first() else {
            return refusal("load", "invalid_load", "load command contained no model bindings");
        };
        if binding.snapshot.is_empty() && binding.view.is_none() {
            return refusal(
                "load",
                "invalid_load",
                "binding has neither snapshot digest nor inline view",
            );
        }

        #[cfg(all(feature = "cuda", feature = "llama"))]
        if !load.devices.is_empty() {
            let device = parse_first_device(&load.devices);
            let budget = self.allocator.snapshot().budget_bytes;
            if let Err(err) = self.ensure_varena_installed(device, budget) {
                return refusal("load", "cuda_init_failed", err);
            }
        }

        let store_path = if binding.store.is_empty() {
            self.root.clone()
        } else {
            PathBuf::from(&binding.store)
        };
        let store = match Store::open(&store_path) {
            Ok(s) => s,
            Err(err) => {
                return refusal("load", "store_open_failed", format!("open store: {err}"));
            }
        };

        let checkpoint = match open_binding_checkpoint(&store, binding) {
            Ok(ck) => ck,
            Err(err) => return refusal("load", "checkpoint_open_failed", err),
        };

        let component = binding.components.first().map(String::as_str);
        let t_plan = Instant::now();
        let plan = match GgufMetadataPlan::from_checkpoint(&checkpoint, component) {
            Ok(p) => p,
            Err(err) => return refusal("load", "metadata_plan_failed", err.to_string()),
        };
        let metadata_plan_ms = t_plan.elapsed().as_secs_f64() * 1000.0;

        let weight_bytes = plan.total_weight_bytes();

        #[cfg(feature = "llama")]
        let engine = match LlamaEngine::load_from_checkpoint(
            &checkpoint,
            &plan,
            &self.engine_config,
            Some(self.allocator.clone()),
        ) {
            Ok(mut eng) => {
                eng.set_metadata_plan_ms(metadata_plan_ms);
                eng
            }
            Err(err) => return refusal("load", "model_load_failed", err.to_string()),
        };

        let prepare_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let snap = self.allocator.snapshot();
        #[cfg(feature = "llama")]
        let (filled_bytes, stages) = {
            let lt = engine.load_timings();
            let mut st = vec![("metadata_plan_ms".to_owned(), lt.metadata_plan_ms)];
            if let Some(d2h) = lt.disk_to_host_ms {
                st.push(("disk_to_host_ms".to_owned(), d2h));
            }
            if let Some(h2d) = lt.host_to_device_ms {
                st.push(("host_to_device_ms".to_owned(), h2d));
            }
            st.push(("model_load_ms".to_owned(), lt.model_load_ms));
            st.push(("context_init_ms".to_owned(), lt.context_init_ms));
            (Some(engine.filled_bytes()), st)
        };
        #[cfg(not(feature = "llama"))]
        let (filled_bytes, stages) = (None, vec![("metadata_plan_ms".to_owned(), metadata_plan_ms)]);

        #[cfg(feature = "cuda")]
        let (device_free_bytes, device_total_bytes) = self
            .varena
            .as_ref()
            .and_then(|v| v.room(self.engine_config.main_gpu).ok())
            .map_or((None, None), |r| {
                (Some(r.free as i64), Some(r.capacity as i64))
            });
        #[cfg(not(feature = "cuda"))]
        let (device_free_bytes, device_total_bytes) = (None, None);

        let facts = LoadFacts {
            prepare_ms: Some(prepare_ms),
            stages,
            filled_bytes,
            device_free_bytes,
            device_total_bytes,
            allocator_bytes: Some(snap.live_bytes as i64),
            reserved_bytes: snap.budget_bytes.map(|b| b as i64),
            rss_bytes: peak_host_rss_bytes().map(|b| b as i64),
            ..LoadFacts::default()
        };

        self.constructions.insert(
            load.construction,
            LoadedConstruction {
                snapshot: binding.snapshot.clone(),
                checkpoint,
                plan,
                weight_bytes,
                #[cfg(feature = "llama")]
                engine,
            },
        );

        json!({
            "reply": "load",
            "ok": true,
            "reused": false,
            "facts": facts,
        })
    }

    fn on_prepare(&mut self, req: PrepareRequest) -> Value {
        match GenerationRequest::from_payload(&req.payload.0) {
            Ok(parsed) => {
                let features = json!({
                    "max_tokens": parsed.max_tokens,
                    "temperature": parsed.temperature,
                    "top_p": parsed.top_p,
                    "prompt_chars": parsed.prompt.len(),
                });
                self.prepared
                    .insert(req.request_id.clone(), (req.construction, parsed));
                json!({
                    "reply": "prepare_request",
                    "ok": true,
                    "request_id": req.request_id,
                    "features": features,
                })
            }
            Err(detail) => json!({
                "reply": "prepare_request",
                "ok": false,
                "request_id": req.request_id,
                "code": "invalid_request",
                "detail": detail,
                "terminal": "refused",
                "origin": "request",
            }),
        }
    }

    fn on_map(&self, map: Map) -> Value {
        if !self.constructions.contains_key(&map.construction) {
            return json!({
                "reply": "map",
                "ok": false,
                "request_id": map.request_id,
                "code": "construction_not_loaded",
                "detail": format!("construction `{}` is not loaded", map.construction),
                "terminal": "refused",
                "origin": "runtime",
            });
        }
        json!({
            "reply": "map",
            "ok": true,
            "request_id": map.request_id,
            "prepared": false,
        })
    }

    fn on_release(&mut self, release: Release) {
        for id in release.constructions {
            self.constructions.remove(&id);
        }
    }

    fn on_invoke<W: Write>(&mut self, invoke: Invoke, writer: &mut W) -> io::Result<Value> {
        let Some((prepared_construction, req)) = self.prepared.remove(&invoke.request_id) else {
            return Ok(invoke_failure(
                &invoke.request_id,
                "refused",
                "request",
                "request_not_prepared",
                "invoke arrived without a matching prepare_request",
            ));
        };
        if prepared_construction != invoke.construction {
            return Ok(invoke_failure(
                &invoke.request_id,
                "refused",
                "request",
                "construction_mismatch",
                "invoke construction differs from prepare_request",
            ));
        }
        if !self.constructions.contains_key(&invoke.construction) {
            return Ok(invoke_failure(
                &invoke.request_id,
                "refused",
                "runtime",
                "construction_not_loaded",
                format!("construction `{}` is not loaded", invoke.construction),
            ));
        }

        let cancel_flag = acquire_cancel_flag(&self.canceled, &invoke.request_id);

        #[cfg(test)]
        if let Some(mut hook) = self.test_invoke_hook.take() {
            let alloc_at_start = self.allocator.snapshot().live_bytes;
            let request_id = invoke.request_id.clone();
            let mut emit = |delta: &str| send_text_delta(writer, &request_id, "text", 0, delta);
            let res = hook(&req, &cancel_flag, &mut emit);
            self.test_invoke_hook = Some(hook);
            clear_cancel_flag(&self.canceled, &invoke.request_id);
            let output = res?;
            return self.finish_invoke_reply(&invoke, alloc_at_start, &output);
        }

        #[cfg(not(feature = "llama"))]
        {
            let _ = (req, writer, cancel_flag);
            clear_cancel_flag(&self.canceled, &invoke.request_id);
            Ok(invoke_failure(
                &invoke.request_id,
                "failed",
                "runtime",
                "llama_backend_unavailable",
                "cozy-llm binary was compiled without `--features llama`",
            ))
        }

        #[cfg(feature = "llama")]
        {
            let alloc_at_start = self.allocator.snapshot().live_bytes;
            let request_id = invoke.request_id.clone();
            let loaded = self
                .constructions
                .get_mut(&invoke.construction)
                .expect("construction presence verified above");
            let gen_result = loaded.engine.generate(&req, Some(&cancel_flag), |delta| {
                send_text_delta(writer, &request_id, "text", 0, delta)
            });
            clear_cancel_flag(&self.canceled, &invoke.request_id);

            let output = match gen_result {
                Ok(out) => out,
                Err(crate::engine::EngineError::StreamIo(io_err)) => return Err(io_err),
                Err(err) => {
                    return Ok(invoke_failure(
                        &invoke.request_id,
                        "failed",
                        "runtime",
                        "llama_generate_failed",
                        err.to_string(),
                    ));
                }
            };

            self.finish_invoke_reply(&invoke, alloc_at_start, &output)
        }
    }

    #[cfg(any(feature = "llama", test))]
    fn finish_invoke_reply(
        &self,
        invoke: &Invoke,
        alloc_at_start: u64,
        output: &GenerationOutput,
    ) -> io::Result<Value> {
        let doc = json!({
            "text": output.text,
            "finish_reason": output.stats.finish_reason,
            "usage": {
                "prompt_tokens": output.stats.prompt_tokens,
                "completion_tokens": output.stats.generated_tokens,
                "total_tokens": output.stats.prompt_tokens + output.stats.generated_tokens,
            },
            "timing": {
                "ttft_ms": output.stats.ttft_ms,
                "prefill_ms": output.stats.prefill_ms,
                "decode_ms": output.stats.decode_ms,
                "total_ms": output.stats.total_ms,
                "prompt_tok_per_s": output.stats.prompt_tok_per_s,
                "decode_tok_per_s": output.stats.decode_tok_per_s,
            },
        });
        let (digest, length) = write_result_document(&invoke.spool, &doc)?;

        let snap = self.allocator.snapshot();
        let memory = self.memory_snapshot(output.stats.memory_breakdown.as_ref());

        let metrics = Metrics {
            handler_ms: Some(output.stats.total_ms),
            peak_vram_bytes: Some(snap.peak_bytes as i64),
            allocated_at_start_bytes: Some(alloc_at_start as i64),
            working_peak_vram_bytes: Some(snap.peak_bytes as i64),
            rss_at_end_bytes: peak_host_rss_bytes().map(|b| b as i64),
            gpu_count: Some(u32::from(self.engine_config.n_gpu_layers != 0)),
            ..Metrics::default()
        };

        let outcome = if output.stats.finish_reason == "cancelled" {
            json!({
                "terminal": "canceled",
                "origin": "request",
                "code": "canceled",
                "message": "request canceled",
            })
        } else {
            json!({
                "terminal": "succeeded",
            })
        };

        Ok(json!({
            "reply": "invoke",
            "ok": true,
            "request_id": invoke.request_id,
            "quiescent": true,
            "outcome": outcome,
            "result_ref": {
                "digest": digest,
                "length": length,
            },
            "metrics": metrics,
            "memory": memory,
        }))
    }
}

impl Drop for ExecutorServer {
    fn drop(&mut self) {
        if let Err(err) = self.shutdown() {
            tracing::error!("cozy-llm shutdown error: {err}");
        }
    }
}

/// Emit one streaming text delta frame (`executor_api::Event::Progress`, `kind: "text"`).
pub fn send_text_delta<W: Write>(
    writer: &mut W,
    request_id: &str,
    output: &str,
    index: u32,
    delta: &str,
) -> io::Result<()> {
    write_frame(
        writer,
        &json!({
            "event": "progress",
            "request_id": request_id,
            "kind": "text",
            "text": {
                "output": output,
                "index": index,
                "delta": delta,
            }
        }),
    )
}

/// Write the canonical result JSON to `<spool>/result.canonical` and return `(sha256:<hex>, len)`.
pub fn write_result_document(spool: &Path, doc: &Value) -> io::Result<(String, u64)> {
    fs::create_dir_all(spool)?;
    let bytes = serde_json::to_vec(doc)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    let path = spool.join(RESULT_DOCUMENT);
    fs::write(&path, &bytes)?;
    let digest = format!("sha256:{}", hex_digest(&bytes));
    Ok((digest, bytes.len() as u64))
}

fn open_binding_checkpoint(
    store: &Store,
    binding: &executor_api::Binding,
) -> Result<Checkpoint, String> {
    if let Some(view) = &binding.view {
        let header = base64::engine::general_purpose::STANDARD
            .decode(&view.header)
            .map_err(|e| format!("decode view header base64: {e}"))?;
        let own = view
            .own
            .iter()
            .map(|b64| {
                base64::engine::general_purpose::STANDARD
                    .decode(b64)
                    .map_err(|e| format!("decode view own base64: {e}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        return store
            .view(&header, &own)
            .map_err(|e| format!("open memory view: {e}"));
    }

    open_checkpoint_by_id(store, &binding.snapshot)
}

fn mark_cancelled(registry: &Mutex<HashMap<String, Arc<AtomicBool>>>, request_id: &str) {
    let mut map = registry.lock().expect("cancel registry lock poisoned");
    map.entry(request_id.to_owned())
        .and_modify(|flag| flag.store(true, Ordering::Release))
        .or_insert_with(|| Arc::new(AtomicBool::new(true)));
}

fn acquire_cancel_flag(
    registry: &Mutex<HashMap<String, Arc<AtomicBool>>>,
    request_id: &str,
) -> Arc<AtomicBool> {
    let mut map = registry.lock().expect("cancel registry lock poisoned");
    map.entry(request_id.to_owned())
        .or_insert_with(|| Arc::new(AtomicBool::new(false)))
        .clone()
}

fn clear_cancel_flag(registry: &Mutex<HashMap<String, Arc<AtomicBool>>>, request_id: &str) {
    let mut map = registry.lock().expect("cancel registry lock poisoned");
    map.remove(request_id);
}

fn clear_and_mark_cancelled(registry: &Mutex<HashMap<String, Arc<AtomicBool>>>, request_id: &str) {
    let mut map = registry.lock().expect("cancel registry lock poisoned");
    if let Some(flag) = map.remove(request_id) {
        flag.store(true, Ordering::Release);
    }
}

fn invalid_command_reply(detail: String) -> Value {
    json!({
        "reply": "",
        "ok": false,
        "code": "invalid_command",
        "detail": detail,
        "terminal": "refused",
        "origin": "request",
    })
}

fn refusal(reply: &str, code: &str, detail: impl Into<String>) -> Value {
    json!({
        "reply": reply,
        "ok": false,
        "code": code,
        "detail": detail.into(),
        "terminal": "refused",
        "origin": "runtime",
    })
}

fn invoke_failure(
    request_id: &str,
    terminal: &str,
    origin: &str,
    code: &str,
    message: impl Into<String>,
) -> Value {
    json!({
        "reply": "invoke",
        "ok": false,
        "request_id": request_id,
        "quiescent": true,
        "outcome": {
            "terminal": terminal,
            "origin": origin,
            "code": code,
            "message": message.into(),
        },
    })
}

fn connect_local_stream(endpoint: &Path) -> io::Result<LocalStream> {
    #[cfg(unix)]
    {
        LocalStream::connect(endpoint)
    }
    #[cfg(windows)]
    {
        LocalStream::connect(endpoint).map_err(io::Error::from)
    }
}

fn process_ids(pid: u32) -> (u32, u32) {
    let ppid = platform::process::parent_of(pid).unwrap_or(0);
    #[cfg(unix)]
    let pgid = rustix::process::getpgrp().as_raw_pid() as u32;
    #[cfg(not(unix))]
    let pgid = pid;
    (ppid, pgid)
}

#[cfg(test)]
mod tests {
    use super::*;
    use executor_api::{Cancel, Frame, Json as ExecJson};
    use std::io::Cursor;

    #[test]
    fn frame_round_trip_matches_seam_wire_format() {
        let mut wire = Vec::new();
        let payload = json!({"cmd": "hello"});
        write_frame(&mut wire, &payload).expect("write");
        let len = u32::from_be_bytes(wire[..4].try_into().unwrap()) as usize;
        assert_eq!(len, wire.len() - 4);

        let mut cursor = Cursor::new(wire);
        let read = read_frame(&mut cursor).expect("read").expect("some");
        let cmd = Command::decode(&read).expect("decode Command::Hello");
        assert_eq!(cmd.name(), "hello");
    }

    #[test]
    fn hello_start_prepare_cancel_lifecycle_decodes_as_executor_api_frames() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut server = ExecutorServer::with_default_allocator(dir.path().to_path_buf());
        let mut sink = Vec::new();

        // 1. Hello
        let hello_val = server
            .handle(Command::Hello, &mut sink)
            .expect("hello")
            .expect("reply");
        let hello: Frame = serde_json::from_value(hello_val).expect("parse Frame");
        assert!(hello.ok);
        assert_eq!(hello.reply, "hello");
        assert_eq!(hello.hello.pid, std::process::id());
        assert_eq!(hello.hello.releases, 1);

        // 2. Start with budget
        let start = Start {
            devices: "0".into(),
            application: "llm".into(),
            package_interface: PathBuf::new(),
            sequence_parallel_degree: 1,
            import_only: false,
            call_interfaces: Vec::new(),
            constructions: Vec::new(),
            memo: None,
            gpu_memory_limit: Some(8 << 30),
            shared: true,
            display_limit: vec![6 << 30],
            display_pace: None,
            dev: false,
        };
        let start_val = server
            .handle(Command::Start(start), &mut sink)
            .expect("start")
            .expect("reply");
        assert_eq!(start_val["ok"], true);
        assert_eq!(server.allocator().snapshot().budget_bytes, Some(6 << 30));

        // 3. PrepareRequest + Cancel
        let prep = PrepareRequest {
            request_id: "req-1".into(),
            construction: "c-1".into(),
            entrypoint: "generate".into(),
            payload: ExecJson(json!({
                "prompt": "Hello lighthouse",
                "max_tokens": 64,
                "temperature": 0.0
            })),
            attention_kernel: String::new(),
            bits: 0,
            input_metadata: BTreeMap::new(),
        };
        let prep_val = server
            .handle(Command::PrepareRequest(prep), &mut sink)
            .expect("prepare")
            .expect("reply");
        assert_eq!(prep_val["ok"], true);
        assert_eq!(prep_val["features"]["max_tokens"], 64);

        let cancel_reply = server
            .handle(
                Command::Cancel(Cancel {
                    request_id: "req-1".into(),
                }),
                &mut sink,
            )
            .expect("cancel");
        assert!(cancel_reply.is_none());
    }

    #[cfg(not(feature = "llama"))]
    #[test]
    fn load_map_release_round_trips_real_tensorfs_ggml_checkpoint() {
        use executor_api::{Binding, Level};
        use tensorfs::format::decode::ggml::Type as GgmlType;
        use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Encoding, Header, Part, Tensor};

        let dir = tempfile::tempdir().expect("tempdir");
        let store = Store::open(dir.path()).expect("open store");
        let chunk = vec![0xABu8; 4096];
        let chunk_ref = store.put_bytes(&chunk).expect("put chunk");

        let q8_0 = GgmlType::by_name("q8_0").expect("q8_0");
        let mut gguf_kv = serde_json::Map::new();
        gguf_kv.insert(
            "general.architecture".into(),
            json!({"type": "STRING", "value": "qwen35"}),
        );
        let mut config = Config::new();
        config.insert("gguf".into(), Value::Object(gguf_kv));

        let header = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "model".into(),
                class: ClassRef::new("cozy", "0", "ggml"),
                config,
                tensors: vec![Tensor {
                    key: "blk.0.attn_q.weight".into(),
                    dtype: Dtype::F32,
                    shape: vec![1, 32],
                    body: Body::Encoded {
                        encoding: Encoding {
                            scheme: "ggml.q8_0".into(),
                            params: BTreeMap::from([("block_size".into(), q8_0.block.into())]),
                        },
                        parts: vec![Part {
                            role: "blocks".into(),
                            dtype: Dtype::U8,
                            shape: vec![1, 1, 34],
                            chunk: 0,
                            offset: 0,
                            length: 34,
                        }],
                    },
                }],
                assets: BTreeMap::new(),
                config_file: None,
            }],
            BTreeMap::new(),
        )
        .expect("header");
        let header_ref = store
            .put_bytes(&header.to_cbor().expect("cbor"))
            .expect("put header");

        let mut server = ExecutorServer::with_default_allocator(dir.path().to_path_buf());
        let mut sink = Vec::new();

        let load = Load {
            construction: "c-qwen".into(),
            tensorfs: None,
            actor: String::new(),
            devices: "0".into(),
            sequence_parallel_degree: 1,
            models: vec![Binding {
                store: dir.path().to_string_lossy().into_owned(),
                snapshot: header_ref.id(),
                components: vec!["model".into()],
                ..Binding::default()
            }],
            attention_pin: String::new(),
        };
        let load_reply = server
            .handle(Command::Load(Box::new(load.clone())), &mut sink)
            .expect("load")
            .expect("reply");
        assert_eq!(load_reply["ok"], true);
        assert_eq!(load_reply["reused"], false);
        // No GPU weight transfer has occurred in Slice 1 `on_load`; must not report fake filled_bytes.
        assert!(load_reply["facts"]["filled_bytes"].is_null());

        // PrepareRequest + Invoke on the loaded construction must refuse honestly (never ok: true).
        let prep_reply = server
            .handle(
                Command::PrepareRequest(PrepareRequest {
                    request_id: "req-invoke".into(),
                    construction: "c-qwen".into(),
                    entrypoint: "generate".into(),
                    payload: ExecJson(json!({"prompt": "Hello"})),
                    attention_kernel: String::new(),
                    bits: 0,
                    input_metadata: BTreeMap::new(),
                }),
                &mut sink,
            )
            .expect("prepare")
            .expect("reply");
        assert_eq!(prep_reply["ok"], true);

        let invoke: Invoke = serde_json::from_value(json!({
            "request_id": "req-invoke",
            "construction": "c-qwen",
            "entrypoint": "generate",
            "spool": dir.path().join("spool"),
        }))
        .expect("deserialize Invoke");
        let invoke_reply = server
            .handle(Command::Invoke(Box::new(invoke)), &mut sink)
            .expect("invoke")
            .expect("reply");
        assert_eq!(invoke_reply["ok"], false);
        assert_eq!(invoke_reply["outcome"]["terminal"], "failed");
        assert_eq!(invoke_reply["outcome"]["code"], "llama_backend_unavailable");

        // Second Load of same construction reuses cached state.
        let reuse_reply = server
            .handle(Command::Load(Box::new(load)), &mut sink)
            .expect("reuse")
            .expect("reply");
        assert_eq!(reuse_reply["ok"], true);
        assert_eq!(reuse_reply["reused"], true);

        // Map succeeds while loaded.
        let map_reply = server
            .handle(
                Command::Map(Map {
                    construction: "c-qwen".into(),
                    level: Level::Gpu,
                    ..Map::default()
                }),
                &mut sink,
            )
            .expect("map")
            .expect("reply");
        assert_eq!(map_reply["ok"], true);

        // Release unloads the construction (no reply); subsequent Map refuses.
        assert!(server
            .handle(
                Command::Release(Release {
                    constructions: vec!["c-qwen".into()],
                }),
                &mut sink,
            )
            .expect("release")
            .is_none());
        let map_after = server
            .handle(
                Command::Map(Map {
                    construction: "c-qwen".into(),
                    level: Level::Gpu,
                    ..Map::default()
                }),
                &mut sink,
            )
            .expect("map after release")
            .expect("reply");
        assert_eq!(map_after["ok"], false);
        assert_eq!(map_after["code"], "construction_not_loaded");
    }

    #[test]
    fn text_delta_frame_and_result_document_match_executor_api_contract() {
        use executor_api::{Event, Kind};

        let mut wire = Vec::new();
        send_text_delta(&mut wire, "req-42", "text", 0, "hello ").expect("send delta");
        let mut cursor = Cursor::new(wire);
        let raw = read_frame(&mut cursor).expect("read").expect("frame");
        let frame: Frame = serde_json::from_slice(&raw).expect("decode Frame");
        assert_eq!(frame.event, Some(Event::Progress));
        assert_eq!(frame.kind, Kind::Text);
        assert_eq!(frame.request_id, "req-42");
        let text = frame.text.expect("text payload");
        assert_eq!(text.output, "text");
        assert_eq!(text.index, 0);
        assert_eq!(text.delta, "hello ");

        let dir = tempfile::tempdir().expect("tempdir");
        let doc = json!({"text": "hello world", "finish_reason": "stop"});
        let (digest, len) = write_result_document(dir.path(), &doc).expect("write doc");
        assert!(digest.starts_with("sha256:"));
        assert!(len > 0);
        let read_back: Value =
            serde_json::from_slice(&fs::read(dir.path().join(RESULT_DOCUMENT)).expect("read"))
                .expect("json");
        assert_eq!(read_back, doc);
    }

    #[test]
    fn cross_platform_ipc_hello_start_prepare_cancel_round_trip() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (mut client, server_stream) = platform::ipc::pair().expect("ipc pair");
        let root = dir.path().to_path_buf();

        let handle = std::thread::spawn(move || {
            let mut server = ExecutorServer::with_default_allocator(root);
            server.serve_ipc(server_stream).expect("serve_ipc");
            server.shutdown().expect("shutdown");
        });

        // 1. Hello
        write_frame(&mut client, &json!({"cmd": "hello"})).expect("write hello");
        let hello: Frame =
            serde_json::from_slice(&read_frame(&mut client).expect("read").expect("frame"))
                .expect("decode hello");
        assert!(hello.ok);
        assert_eq!(hello.reply, "hello");
        assert_eq!(hello.hello.releases, 1);
        let mem = hello.memory.expect("hello includes memory snapshot");
        assert_eq!(mem["allocator"]["active_allocations"], 0);

        // 2. Start
        write_frame(
            &mut client,
            &json!({"cmd": "start", "devices": "", "application": "llm"}),
        )
        .expect("write start");
        let start_val: Value =
            serde_json::from_slice(&read_frame(&mut client).expect("read").expect("frame"))
                .expect("decode start");
        assert_eq!(start_val["ok"], true);

        // 3. PrepareRequest + out-of-band Cancel + clean EOF
        write_frame(
            &mut client,
            &json!({
                "cmd": "prepare_request",
                "request_id": "req-pre",
                "construction": "c-none",
                "entrypoint": "generate",
                "payload": {"prompt": "hi", "max_tokens": 16}
            }),
        )
        .expect("write prepare");
        let prep_val: Value =
            serde_json::from_slice(&read_frame(&mut client).expect("read").expect("frame"))
                .expect("decode prepare");
        assert_eq!(prep_val["ok"], true);

        write_frame(&mut client, &json!({"cmd": "cancel", "request_id": "req-pre"}))
            .expect("write cancel");
        drop(client);
        handle.join().expect("server thread exited cleanly");
    }

    #[cfg(not(feature = "llama"))]
    #[test]
    fn cross_platform_ipc_streaming_invoke_and_mid_stream_cancel() {
        use std::time::Duration;

        use executor_api::{Event, Kind};
        use tensorfs::format::decode::ggml::Type as GgmlType;
        use tensorfs::format::{
            Body, ClassRef, Component, Config, Dtype, Encoding, Header, Part, Tensor,
        };

        use crate::engine::GenerationStats;

        let dir = tempfile::tempdir().expect("tempdir");
        let store = Store::open(dir.path()).expect("open store");
        let chunk = vec![0x5Au8; 4096];
        let chunk_ref = store.put_bytes(&chunk).expect("put chunk");

        let q8_0 = GgmlType::by_name("q8_0").expect("q8_0");
        let mut gguf_kv = serde_json::Map::new();
        gguf_kv.insert(
            "general.architecture".into(),
            json!({"type": "STRING", "value": "qwen2"}),
        );
        let mut config = Config::new();
        config.insert("gguf".into(), Value::Object(gguf_kv));

        let header = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "model".into(),
                class: ClassRef::new("cozy", "0", "ggml"),
                config,
                tensors: vec![Tensor {
                    key: "blk.0.attn_q.weight".into(),
                    dtype: Dtype::F32,
                    shape: vec![1, 32],
                    body: Body::Encoded {
                        encoding: Encoding {
                            scheme: "ggml.q8_0".into(),
                            params: BTreeMap::from([("block_size".into(), q8_0.block.into())]),
                        },
                        parts: vec![Part {
                            role: "blocks".into(),
                            dtype: Dtype::U8,
                            shape: vec![1, 1, 34],
                            chunk: 0,
                            offset: 0,
                            length: 34,
                        }],
                    },
                }],
                assets: BTreeMap::new(),
                config_file: None,
            }],
            BTreeMap::new(),
        )
        .expect("header");
        let header_ref = store
            .put_bytes(&header.to_cbor().expect("cbor"))
            .expect("put header");

        let (mut client, server_stream) = platform::ipc::pair().expect("ipc pair");
        let root = dir.path().to_path_buf();

        let server_thread = std::thread::spawn(move || {
            let mut server = ExecutorServer::with_default_allocator(root);
            server.test_invoke_hook = Some(Box::new(|req, cancel, on_delta| {
                let mut text = String::new();
                let mut tokens = Vec::new();
                let mut finish_reason = "length";
                for step in 0..req.max_tokens {
                    if cancel.load(Ordering::Acquire) {
                        finish_reason = "cancelled";
                        break;
                    }
                    let piece = format!("t{step} ");
                    text.push_str(&piece);
                    tokens.push(step as i32);
                    on_delta(&piece)?;
                    // Yield briefly so concurrent Cancel arrives mid-stream during long requests.
                    if req.max_tokens > 10 {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                }
                let n = tokens.len() as u32;
                Ok(GenerationOutput {
                    text,
                    tokens,
                    stats: GenerationStats {
                        prompt_tokens: 4,
                        generated_tokens: n,
                        decode_steps: n.saturating_sub(1),
                        ttft_ms: 1.0,
                        prefill_ms: 1.0,
                        decode_ms: 5.0,
                        total_ms: 6.0,
                        prompt_tok_per_s: 4000.0,
                        decode_tok_per_s: 200.0,
                        finish_reason: finish_reason.to_owned(),
                        memory_breakdown: None,
                    },
                })
            }));
            server.serve_ipc(server_stream).expect("serve_ipc");
            server.shutdown().expect("shutdown");
        });

        let read_json = |s: &mut LocalStream| -> Value {
            let raw = read_frame(s).expect("read frame").expect("non-eof frame");
            serde_json::from_slice(&raw).expect("valid json")
        };

        // 1. Hello + Start + Load
        write_frame(&mut client, &json!({"cmd": "hello"})).expect("hello");
        assert_eq!(read_json(&mut client)["ok"], true);

        write_frame(
            &mut client,
            &json!({"cmd": "start", "devices": "", "application": "llm"}),
        )
        .expect("start");
        assert_eq!(read_json(&mut client)["ok"], true);

        write_frame(
            &mut client,
            &json!({
                "cmd": "load",
                "construction": "c-stream",
                "devices": "",
                "models": [{
                    "store": dir.path().to_string_lossy(),
                    "snapshot": header_ref.id(),
                    "components": ["model"],
                }],
            }),
        )
        .expect("load");
        let load_reply = read_json(&mut client);
        assert_eq!(load_reply["ok"], true);
        assert_eq!(load_reply["reused"], false);

        // 2. First Invoke: full streaming completion + canonical result verification.
        write_frame(
            &mut client,
            &json!({
                "cmd": "prepare_request",
                "request_id": "req-full",
                "construction": "c-stream",
                "entrypoint": "generate",
                "payload": {"prompt": "Hello", "max_tokens": 4, "temperature": 0.0}
            }),
        )
        .expect("prepare full");
        assert_eq!(read_json(&mut client)["ok"], true);

        let spool1 = dir.path().join("spool-1");
        write_frame(
            &mut client,
            &json!({
                "cmd": "invoke",
                "request_id": "req-full",
                "construction": "c-stream",
                "entrypoint": "generate",
                "spool": spool1,
            }),
        )
        .expect("invoke full");

        let mut deltas1 = Vec::new();
        let reply1 = loop {
            let val = read_json(&mut client);
            if val.get("event").and_then(Value::as_str) == Some("progress") {
                let frame: Frame = serde_json::from_value(val).expect("decode progress");
                assert_eq!(frame.event, Some(Event::Progress));
                assert_eq!(frame.kind, Kind::Text);
                assert_eq!(frame.request_id, "req-full");
                deltas1.push(frame.text.expect("text").delta);
            } else {
                break val;
            }
        };
        assert_eq!(deltas1, vec!["t0 ", "t1 ", "t2 ", "t3 "]);
        assert_eq!(reply1["ok"], true);
        assert_eq!(reply1["quiescent"], true);
        assert_eq!(reply1["outcome"]["terminal"], "succeeded");
        let canon1: Value = serde_json::from_slice(
            &fs::read(spool1.join(RESULT_DOCUMENT)).expect("read canonical 1"),
        )
        .expect("json");
        assert_eq!(canon1["text"], "t0 t1 t2 t3 ");
        assert_eq!(canon1["finish_reason"], "length");

        // 3. Second Invoke: interrupt mid-stream with concurrent Cancel after 3 deltas!
        write_frame(
            &mut client,
            &json!({
                "cmd": "prepare_request",
                "request_id": "req-cancel",
                "construction": "c-stream",
                "entrypoint": "generate",
                "payload": {"prompt": "Count forever", "max_tokens": 200, "temperature": 0.0}
            }),
        )
        .expect("prepare cancel");
        assert_eq!(read_json(&mut client)["ok"], true);

        let spool2 = dir.path().join("spool-2");
        write_frame(
            &mut client,
            &json!({
                "cmd": "invoke",
                "request_id": "req-cancel",
                "construction": "c-stream",
                "entrypoint": "generate",
                "spool": spool2,
            }),
        )
        .expect("invoke cancel");

        let mut deltas2 = Vec::new();
        let mut cancel_sent = false;
        let reply2 = loop {
            let val = read_json(&mut client);
            if val.get("event").and_then(Value::as_str) == Some("progress") {
                let frame: Frame = serde_json::from_value(val).expect("decode progress");
                deltas2.push(frame.text.expect("text").delta);
                if deltas2.len() == 3 && !cancel_sent {
                    write_frame(
                        &mut client,
                        &json!({"cmd": "cancel", "request_id": "req-cancel"}),
                    )
                    .expect("send mid-stream cancel");
                    cancel_sent = true;
                }
            } else {
                break val;
            }
        };
        assert!(cancel_sent, "must have sent cancel mid-stream");
        assert!(
            deltas2.len() >= 3 && deltas2.len() < 20,
            "cancel must interrupt generation well before 200 tokens, got {}",
            deltas2.len()
        );
        assert_eq!(reply2["ok"], true);
        assert_eq!(reply2["quiescent"], true);
        assert_eq!(reply2["outcome"]["terminal"], "canceled");
        let canon2: Value = serde_json::from_slice(
            &fs::read(spool2.join(RESULT_DOCUMENT)).expect("read canonical 2"),
        )
        .expect("json");
        assert_eq!(canon2["finish_reason"], "cancelled");
        assert_eq!(canon2["text"], deltas2.concat());

        // 4. Third Invoke after cancel succeeds cleanly (no stale cancel state).
        write_frame(
            &mut client,
            &json!({
                "cmd": "prepare_request",
                "request_id": "req-after",
                "construction": "c-stream",
                "entrypoint": "generate",
                "payload": {"prompt": "Again", "max_tokens": 2, "temperature": 0.0}
            }),
        )
        .expect("prepare after");
        assert_eq!(read_json(&mut client)["ok"], true);

        let spool3 = dir.path().join("spool-3");
        write_frame(
            &mut client,
            &json!({
                "cmd": "invoke",
                "request_id": "req-after",
                "construction": "c-stream",
                "entrypoint": "generate",
                "spool": spool3,
            }),
        )
        .expect("invoke after");
        let reply3 = loop {
            let val = read_json(&mut client);
            if val.get("event").is_none() {
                break val;
            }
        };
        assert_eq!(reply3["ok"], true);
        assert_eq!(reply3["outcome"]["terminal"], "succeeded");

        // 5. Release -> Map refuses + Hello reports 0 active allocations -> EOF clean exit.
        write_frame(
            &mut client,
            &json!({"cmd": "release", "constructions": ["c-stream"]}),
        )
        .expect("release");
        write_frame(
            &mut client,
            &json!({"cmd": "map", "construction": "c-stream", "level": "gpu"}),
        )
        .expect("map");
        let map_reply = read_json(&mut client);
        assert_eq!(map_reply["ok"], false);
        assert_eq!(map_reply["code"], "construction_not_loaded");

        write_frame(&mut client, &json!({"cmd": "hello"})).expect("hello after release");
        let hello_after = read_json(&mut client);
        assert_eq!(hello_after["ok"], true);
        assert_eq!(hello_after["memory"]["allocator"]["active_allocations"], 0);
        assert_eq!(hello_after["memory"]["allocator"]["live_bytes"], 0);

        drop(client);
        server_thread.join().expect("server exited cleanly");
    }

    #[test]
    fn cross_platform_ipc_connect_and_listen_round_trip() {
        let dir = tempfile::tempdir().expect("tempdir");
        let endpoint = dir.path().join("llm-connect.ipc");
        let listener = LocalListener::bind(&endpoint).expect("bind LocalListener");
        let ep_clone = endpoint.clone();
        let root = dir.path().to_path_buf();

        let worker = std::thread::spawn(move || {
            let mut server = ExecutorServer::with_default_allocator(root);
            server.serve_connect(&ep_clone).expect("serve_connect");
            server.shutdown().expect("shutdown");
        });

        let own = Exact::open(&Birth::own().unwrap()).unwrap().unwrap();
        let mut peer = listener.accept_unless(&own).unwrap().unwrap();
        write_frame(&mut peer, &json!({"cmd": "hello"})).expect("hello");
        let hello: Frame =
            serde_json::from_slice(&read_frame(&mut peer).unwrap().unwrap()).unwrap();
        assert!(hello.ok);
        assert_eq!(hello.reply, "hello");
        assert_eq!(hello.hello.pid, std::process::id());
        let _ = peer.shutdown(std::net::Shutdown::Both);
        drop(peer);
        worker.join().expect("connect worker exited cleanly");
    }
}
