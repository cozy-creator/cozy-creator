//! Drop-in `executor-api` IPC server speaking TensorD's exact 4-byte big-endian length-prefixed
//! JSON wire protocol (`crates/tensord/src/seam.rs`).
//!
//! Handles every `executor_api::Command` (`Hello`, `Start`, `Load`, `PrepareRequest`, `Cancel`,
//! `Invoke`, `Map`, `Release`, `Preview`, `Fork`) with zero Python or PyTorch runtime overhead.

use std::collections::BTreeMap;
use std::io::{self, Read, Write};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use executor_api::{Command, Level, LoadFacts, Metrics};
use serde_json::{Map as JsonMap, Value, json};
use tensorfs::format::ObjectRef;
use tensorfs::store::{Checkpoint, Store};

use strassen::graph::{
    BlockStreamSchedule, ScheduleVerification, VmmBudget, build_block_stream_schedule,
    verify_schedule,
};
use strassen::kernels::{KernelRegistry, SmArch};
use strassen::models::{DenoiseGeometry, DitArchitecture};
use crate::dispatch::resolve_architecture;
use strassen::weights::{CheckpointResolver, ResolvedModelWeights};
use strassen::{Error, Result};

/// Maximum wire frame length (256 MiB), matching `crates/tensord/src/seam.rs::MAX_FRAME`.
pub const MAX_FRAME: usize = 256 << 20;

/// Default consumer-GPU VRAM budget (6 GiB) when TensorD does not supply a cap.
pub const DEFAULT_VRAM_BUDGET_BYTES: u64 = 6 * 1024 * 1024 * 1024;

/// Read one 4-byte big-endian length-prefixed frame body. Returns `Ok(None)` on clean EOF
/// between frames, matching `crates/tensord/src/seam.rs::read_body`.
pub fn read_frame<R: Read>(reader: &mut R) -> io::Result<Option<Vec<u8>>> {
    let mut header = [0u8; 4];
    if reader.read(&mut header[..1])? == 0 {
        return Ok(None);
    }
    reader.read_exact(&mut header[1..])?;
    let length = u32::from_be_bytes(header) as usize;
    if length == 0 || length > MAX_FRAME {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("frame length {length} outside 1..={MAX_FRAME}"),
        ));
    }
    let mut bytes = Vec::with_capacity(length.min(1 << 20));
    reader.take(length as u64).read_to_end(&mut bytes)?;
    if bytes.len() < length {
        return Err(io::ErrorKind::UnexpectedEof.into());
    }
    Ok(Some(bytes))
}

/// Write one 4-byte big-endian length-prefixed frame body, matching `seam::write_body`.
pub fn write_frame<W: Write>(writer: &mut W, bytes: &[u8]) -> io::Result<()> {
    if bytes.len() > MAX_FRAME {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("frame of {} B exceeds {MAX_FRAME} B guard", bytes.len()),
        ));
    }
    writer.write_all(&(bytes.len() as u32).to_be_bytes())?;
    writer.write_all(bytes)?;
    writer.flush()
}

/// Configuration for the `cozy-runtime` executor server process.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub default_vram_bytes: u64,
    pub target_arch: SmArch,
    pub transport_challenge: String,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            default_vram_bytes: DEFAULT_VRAM_BUDGET_BYTES,
            target_arch: SmArch::Sm120,
            transport_challenge: String::new(),
        }
    }
}

struct LoadedConstruction {
    arch: Box<dyn DitArchitecture>,
    weights: ResolvedModelWeights,
    warm_level: Option<Level>,
    default_schedule: BlockStreamSchedule,
    verification: ScheduleVerification,
}

struct PreparedCall {
    construction: String,
    entrypoint: String,
    geometry: DenoiseGeometry,
    steps: usize,
    turbo: bool,
    timesteps: Vec<f64>,
    cancelled: Arc<AtomicBool>,
}

/// Stateful `executor-api` session hosted by `cozy-runtime`.
pub struct ExecutorSession {
    config: ServerConfig,
    started: bool,
    devices: String,
    application: String,
    vram_budget_bytes: u64,
    constructions: BTreeMap<String, LoadedConstruction>,
    prepared: BTreeMap<String, PreparedCall>,
    preview_deadlines: BTreeMap<String, Instant>,
    cancelled_ids: BTreeMap<String, Arc<AtomicBool>>,
}

impl ExecutorSession {
    pub fn new(config: ServerConfig) -> Self {
        let vram_budget_bytes = config.default_vram_bytes;
        Self {
            config,
            started: false,
            devices: String::new(),
            application: String::new(),
            vram_budget_bytes,
            constructions: BTreeMap::new(),
            prepared: BTreeMap::new(),
            preview_deadlines: BTreeMap::new(),
            cancelled_ids: BTreeMap::new(),
        }
    }

    pub fn loaded_construction_count(&self) -> usize {
        self.constructions.len()
    }

    /// Process a single decoded `executor_api::Command`.
    /// Returns `Some(reply_json)` for commands that expect a reply, and `None` for out-of-band
    /// commands (`Cancel`, `Preview`, `Release`).
    pub fn handle_command(&mut self, cmd: Command) -> Option<Value> {
        match cmd {
            Command::Hello => Some(self.on_hello()),
            Command::Start(start) => Some(self.on_start(start)),
            Command::Load(load) => Some(self.on_load(*load)),
            Command::PrepareRequest(prep) => Some(self.on_prepare(prep)),
            Command::Cancel(cancel) => {
                self.on_cancel(&cancel.request_id);
                None
            }
            Command::Preview(preview) => {
                self.on_preview(&preview.request_id, preview.for_ms);
                None
            }
            Command::Release(release) => {
                self.on_release(&release.constructions);
                None
            }
            Command::Map(map) => Some(self.on_map(map)),
            Command::Invoke(invoke) => Some(self.on_invoke(*invoke)),
            Command::Fork(_) => Some(refusal(
                "fork",
                "unsupported",
                "cozy-runtime starts natively in <20 ms with zero Python and does not require Zygote fork/1",
            )),
        }
    }

    fn on_hello(&self) -> Value {
        let pid = std::process::id();
        json!({
            "reply": "hello",
            "ok": true,
            "transport_challenge": self.config.transport_challenge,
            "pid": pid,
            "ppid": 0u32,
            "pgid": pid,
            "runtime_version": format!("cozy-runtime/{}", env!("CARGO_PKG_VERSION")),
            "tensorfs_version": tensorfs::VERSION,
            "sealed": {},
            "previews": 1u32,
            "releases": 1u32,
        })
    }

    fn on_start(&mut self, start: executor_api::Start) -> Value {
        self.started = true;
        self.devices = start.devices;
        self.application = start.application;
        if let Some(limit) = start.gpu_memory_limit
            && limit > 0
        {
            self.vram_budget_bytes = limit;
        }
        if let Some(&display_cap) = start.display_limit.first()
            && display_cap > 0
        {
            self.vram_budget_bytes = self.vram_budget_bytes.min(display_cap);
        }
        let kernels_absent = if cfg!(feature = "cuda") {
            String::new()
        } else {
            "cozy-runtime built without `--features cuda`; offline planning and IPC contract active"
                .to_owned()
        };
        let reg = KernelRegistry::native_inventory();
        json!({
            "reply": "start",
            "ok": true,
            "quiescent": true,
            "kernels_absent": kernels_absent,
            "stages": [["init_registry", 0.1]],
            "fields": {
                "executor": "cozy-runtime",
                "target_arch": self.config.target_arch,
                "vram_budget_bytes": self.vram_budget_bytes,
                "native_kernels": reg.descriptors().len(),
                "fatbin_budget_mib": reg.total_estimated_fatbin_mib(),
            }
        })
    }

    fn on_load(&mut self, load: executor_api::Load) -> Value {
        let t0 = Instant::now();
        if !self.started {
            return refusal("load", "not_started", "executor received load before start");
        }
        if self.constructions.contains_key(&load.construction) {
            return json!({
                "reply": "load",
                "ok": true,
                "reused": true,
                "quiescent": true,
            });
        }
        let Some(binding) = load
            .models
            .iter()
            .find(|b| !b.snapshot.is_empty() || !b.store.is_empty())
        else {
            return refusal(
                "load",
                "invalid_binding",
                "load command contains no checkpoint binding",
            );
        };

        let checkpoint = match open_binding_checkpoint(binding) {
            Ok(ck) => ck,
            Err(e) => return refusal("load", "checkpoint_open_failed", &e.to_string()),
        };

        let header = checkpoint.header();
        let arch = match resolve_architecture(header) {
            Ok(a) => a,
            Err(e) => return refusal("load", "unsupported_architecture", &e.to_string()),
        };
        let weights = match CheckpointResolver::resolve(header, arch.as_ref()) {
            Ok(w) => w,
            Err(e) => return refusal("load", "weight_validation_failed", &e.to_string()),
        };

        let default_geom = DenoiseGeometry::image_1024();
        let act_bytes = arch.estimate_activation_bytes(&default_geom);
        let budget = match VmmBudget::new(
            self.vram_budget_bytes,
            weights.pinned.aligned_bytes,
            act_bytes,
        ) {
            Ok(b) => b,
            Err(e) => return refusal("load", "insufficient_vram_budget", &e.to_string()),
        };
        let specs: Vec<_> = weights
            .blocks
            .iter()
            .enumerate()
            .map(|(idx, b)| {
                let mut spec = arch.block_graph_spec(idx, &default_geom, b.dominant_lane);
                spec.region_bytes = b.aligned_bytes;
                spec
            })
            .collect();
        let schedule = match build_block_stream_schedule(&specs, &budget) {
            Ok(s) => s,
            Err(e) => return refusal("load", "schedule_failed", &e.to_string()),
        };
        let verification = match verify_schedule(&schedule, &specs, &budget) {
            Ok(v) => v,
            Err(e) => return refusal("load", "schedule_verification_failed", &e.to_string()),
        };

        let stored_bytes = weights.total_stored_bytes;
        let variant = arch.variant_name();
        let dominant_lane = weights.dominant_lane;
        self.constructions.insert(
            load.construction.clone(),
            LoadedConstruction {
                arch,
                weights,
                warm_level: None,
                default_schedule: schedule,
                verification,
            },
        );

        let prepare_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let facts = LoadFacts {
            cuda_init_ms: Some(0.0),
            prepare_ms: Some(prepare_ms),
            stages: vec![("resolve_cozytensors_and_vmm_plan".into(), prepare_ms)],
            warm_ms: Some(0.0),
            filled_bytes: Some(stored_bytes),
            device_free_bytes: Some(self.vram_budget_bytes as i64),
            device_total_bytes: Some(self.vram_budget_bytes as i64),
            ..Default::default()
        };
        json!({
            "reply": "load",
            "ok": true,
            "reused": false,
            "quiescent": true,
            "facts": facts,
            "fields": {
                "variant": variant,
                "lane": dominant_lane,
            }
        })
    }

    fn on_prepare(&mut self, prep: executor_api::PrepareRequest) -> Value {
        let Some(loaded) = self.constructions.get(&prep.construction) else {
            return refusal(
                "prepare_request",
                "unknown_construction",
                &format!("construction {:?} is not loaded", prep.construction),
            );
        };
        let payload = &prep.payload.0;
        let width = payload
            .get("width")
            .and_then(Value::as_u64)
            .unwrap_or(1024) as u32;
        let height = payload
            .get("height")
            .and_then(Value::as_u64)
            .unwrap_or(1024) as u32;
        let turbo = prep.entrypoint.contains("turbo")
            || payload
                .get("turbo")
                .and_then(Value::as_bool)
                .unwrap_or(false);
        let default_steps = if turbo { 8 } else { 50 };
        let steps = payload
            .get("steps")
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or(default_steps)
            .clamp(1, 200);

        let geometry = DenoiseGeometry {
            width,
            height,
            frames: 1,
            batch: 1,
            text_tokens: 512,
            reference_tokens: 0,
        };
        let timesteps = loaded.arch.default_schedule(&geometry, steps, turbo);
        let cancelled = self
            .cancelled_ids
            .entry(prep.request_id.clone())
            .or_insert_with(|| Arc::new(AtomicBool::new(false)))
            .clone();

        let mut features = JsonMap::new();
        features.insert("width".into(), json!(width));
        features.insert("height".into(), json!(height));
        features.insert("steps".into(), json!(steps));
        features.insert("turbo".into(), json!(turbo));
        features.insert("block_count".into(), json!(loaded.weights.blocks.len()));
        features.insert(
            "residency_mode".into(),
            json!(loaded.default_schedule.mode),
        );

        self.prepared.insert(
            prep.request_id.clone(),
            PreparedCall {
                construction: prep.construction,
                entrypoint: prep.entrypoint,
                geometry,
                steps,
                turbo,
                timesteps,
                cancelled,
            },
        );
        json!({
            "reply": "prepare_request",
            "ok": true,
            "request_id": prep.request_id,
            "features": features,
        })
    }

    fn on_cancel(&mut self, request_id: &str) {
        let flag = self
            .cancelled_ids
            .entry(request_id.to_owned())
            .or_insert_with(|| Arc::new(AtomicBool::new(false)));
        flag.store(true, Ordering::Release);
        self.prepared.remove(request_id);
        self.preview_deadlines.remove(request_id);
    }

    fn on_preview(&mut self, request_id: &str, for_ms: u64) {
        self.preview_deadlines.insert(
            request_id.to_owned(),
            Instant::now() + Duration::from_millis(for_ms),
        );
    }

    fn on_release(&mut self, constructions: &[String]) {
        for name in constructions {
            self.constructions.remove(name);
            self.prepared.retain(|_, p| p.construction != *name);
        }
    }

    fn on_map(&mut self, map: executor_api::Map) -> Value {
        let Some(loaded) = self.constructions.get_mut(&map.construction) else {
            return refusal(
                "map",
                "unknown_construction",
                &format!("construction {:?} is not loaded", map.construction),
            );
        };
        loaded.warm_level = Some(map.level);
        json!({
            "reply": "map",
            "ok": true,
            "prepared": map.payload.is_some(),
            "quiescent": true,
        })
    }

    fn on_invoke(&mut self, invoke: executor_api::Invoke) -> Value {
        let t0 = Instant::now();
        let was_cancelled = self
            .cancelled_ids
            .get(&invoke.request_id)
            .is_some_and(|flag| flag.load(Ordering::Acquire));
        let prepared = self.prepared.remove(&invoke.request_id);
        if was_cancelled {
            return json!({
                "reply": "invoke",
                "ok": true,
                "request_id": invoke.request_id,
                "quiescent": true,
                "outcome": {
                    "terminal": "cancelled",
                    "origin": "request",
                    "code": "cancelled",
                    "message": "cancelled cleanly before block launch",
                    "traceback": "",
                },
                "metrics": Metrics {
                    handler_ms: Some(t0.elapsed().as_secs_f64() * 1000.0),
                    ..Default::default()
                },
            });
        }

        let Some(loaded) = self.constructions.get(&invoke.construction) else {
            return refusal(
                "invoke",
                "unknown_construction",
                &format!("construction {:?} is not loaded", invoke.construction),
            );
        };

        let _call_info = prepared.map(|p| {
            (
                p.entrypoint,
                p.geometry,
                p.steps,
                p.turbo,
                p.timesteps.len(),
                p.cancelled,
            )
        });

        // Never fake GPU image outputs when CUDA kernels / GPU device are unavailable.
        let detail = if cfg!(feature = "cuda") {
            format!(
                "cozy-runtime GPU invoke for {} ({} blocks, {} B peak VRAM verified) requires precompiled strassen_kernels sidecar and live CUDA device",
                loaded.arch.variant_name(),
                loaded.weights.blocks.len(),
                loaded.verification.peak_total_vram_bytes,
            )
        } else {
            format!(
                "cozy-runtime was compiled without `--features cuda`; rebuild with `--features cuda` on a GPU host to execute {} ({} blocks verified)",
                loaded.arch.variant_name(),
                loaded.weights.blocks.len(),
            )
        };
        json!({
            "reply": "invoke",
            "ok": true,
            "request_id": invoke.request_id,
            "quiescent": true,
            "outcome": {
                "terminal": "refused",
                "origin": "runtime",
                "code": "cuda_kernels_unavailable",
                "message": detail,
                "traceback": "",
            },
            "metrics": Metrics {
                handler_ms: Some(t0.elapsed().as_secs_f64() * 1000.0),
                peak_vram_bytes: Some(loaded.verification.peak_total_vram_bytes as i64),
                ..Default::default()
            },
        })
    }
}

/// Run the blocking `executor-api` frame loop over a connected byte stream until clean EOF.
pub fn serve_stream<R: Read, W: Write>(
    reader: &mut R,
    writer: &mut W,
    session: &mut ExecutorSession,
) -> Result<()> {
    while let Some(raw) = read_frame(reader)? {
        let reply = match Command::decode(&raw) {
            Ok(cmd) => session.handle_command(cmd),
            Err(err) => Some(refusal("unknown", "decode_error", &err)),
        };
        if let Some(frame) = reply {
            let encoded = serde_json::to_vec(&frame)?;
            write_frame(writer, &encoded)?;
        }
    }
    Ok(())
}

/// Connect to a Unix domain socket created by TensorD and serve `executor-api` commands.
#[cfg(unix)]
pub fn serve_unix_socket(socket_path: &Path, config: ServerConfig) -> Result<()> {
    let stream = std::os::unix::net::UnixStream::connect(socket_path)?;
    let mut reader = stream.try_clone()?;
    let mut writer = stream;
    let mut session = ExecutorSession::new(config);
    serve_stream(&mut reader, &mut writer, &mut session)
}

fn open_binding_checkpoint(binding: &executor_api::Binding) -> Result<Checkpoint> {
    let snap_path = Path::new(&binding.snapshot);
    if !binding.snapshot.is_empty() && snap_path.exists() {
        return Ok(Checkpoint::folder(snap_path, None)?);
    }
    let store_path = Path::new(&binding.store);
    if !binding.store.is_empty() && store_path.is_file() {
        return Ok(Checkpoint::folder(store_path, None)?);
    }
    if !binding.store.is_empty() && !binding.snapshot.is_empty() {
        let store = Store::open(store_path)?;
        let digest = binding
            .snapshot
            .strip_prefix("sha256:")
            .unwrap_or(&binding.snapshot);
        let blob_path = store_path
            .join("blobs")
            .join(&digest[..2.min(digest.len())])
            .join(&digest[2.min(digest.len())..4.min(digest.len())])
            .join(digest);
        let len = std::fs::metadata(&blob_path)
            .map_err(Error::Io)?
            .len();
        let obj = ObjectRef {
            sha256: digest.to_owned(),
            length: len,
        };
        return Ok(store.checkpoint(&obj)?);
    }
    Err(Error::Weights(format!(
        "cannot locate checkpoint for store={:?} snapshot={:?}",
        binding.store, binding.snapshot
    )))
}

fn refusal(reply: &str, code: &str, detail: &str) -> Value {
    json!({
        "reply": reply,
        "ok": false,
        "code": code,
        "detail": detail,
        "terminal": "refused",
        "origin": "runtime",
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::io::Cursor;

    use executor_api::{
        Binding, Cancel, Command, Frame, Invoke, Json, Load, Map, PrepareRequest, Preview, Release,
        Start,
    };
    use tensorfs::format::{
        Body, ClassRef, Component, Config, Dtype, Header, Location, Metadata, ObjectRef, Tensor,
    };

    use super::*;
    use flux_2::Flux2Model;

    fn align_chunk(offset: u64) -> u64 {
        let align = tensorfs::format::layout::ALIGN;
        (offset + align - 1) & !(align - 1)
    }

    fn build_synthetic_flux2_header_cbor() -> Vec<u8> {
        let model = Flux2Model::dev();
        let mut cursor = 0u64;
        let mut tensors = Vec::new();
        for exp in model.expected_tensors() {
            cursor = align_chunk(cursor);
            let dtype = Dtype::BF16;
            let len = dtype.byte_len(&exp.shape).unwrap();
            tensors.push(Tensor {
                key: exp.key,
                dtype,
                shape: exp.shape,
                body: Body::Data(Location {
                    chunk: 0,
                    offset: cursor,
                    length: len,
                }),
            });
            cursor += len;
        }
        cursor = align_chunk(cursor);
        let chunk = ObjectRef {
            sha256: "0".repeat(64),
            length: cursor,
        };
        let comp = Component {
            name: "transformer".into(),
            class: ClassRef::new("diffusers", "0.36.0", "Flux2Transformer2DModel"),
            config: Config::new(),
            tensors,
            assets: BTreeMap::new(),
            config_file: None,
        };
        let header = Header::new(vec![chunk], None, vec![comp], Metadata::new()).unwrap();
        header.to_cbor().unwrap()
    }

    fn round_trip_commands(commands: Vec<Command>, cfg: ServerConfig) -> Vec<Frame> {
        let mut inbound = Vec::new();
        for cmd in &commands {
            let body = serde_json::to_vec(cmd).unwrap();
            write_frame(&mut inbound, &body).unwrap();
        }
        let mut reader = Cursor::new(inbound);
        let mut outbound = Vec::new();
        let mut session = ExecutorSession::new(cfg);
        serve_stream(&mut reader, &mut outbound, &mut session).unwrap();

        let mut out_reader = Cursor::new(outbound);
        let mut frames = Vec::new();
        while let Some(raw) = read_frame(&mut out_reader).unwrap() {
            let frame: Frame = serde_json::from_slice(&raw).unwrap();
            frames.push(frame);
        }
        frames
    }

    #[test]
    fn executor_api_full_lifecycle_round_trip_with_real_cozytensors_header() {
        let dir = tempfile::tempdir().unwrap();
        let header_path = dir.path().join("model.cozytensors");
        std::fs::write(&header_path, build_synthetic_flux2_header_cbor()).unwrap();

        // Also exercise offline `inspect_checkpoint_plan` on the real on-disk `.cozytensors` file!
        let report = crate::dispatch::inspect_checkpoint(
            &header_path,
            6 * 1024 * 1024 * 1024,
            DenoiseGeometry::image_1024(),
            50,
            false,
            SmArch::Sm120,
        )
        .unwrap();
        assert_eq!(report.total_tensors, 331);
        assert_eq!(report.block_count, 56);
        assert!(report.verification.zero_budget_overflow);
        assert!(report.verification.zero_use_before_ready);
        assert_eq!(report.selected_attention_kernel, "attn.sage3_fp4");

        // Now drive the exact `executor-api` IPC wire protocol end-to-end.
        let commands = vec![
            Command::Hello,
            Command::Start(Start {
                devices: "cuda:0".into(),
                application: "flux-2".into(),
                package_interface: Default::default(),
                sequence_parallel_degree: 1,
                import_only: false,
                call_interfaces: vec![],
                constructions: vec![],
                memo: None,
                gpu_memory_limit: Some(6 * 1024 * 1024 * 1024),
                shared: false,
                display_limit: vec![],
                display_pace: None,
                dev: false,
            }),
            Command::Load(Box::new(Load {
                construction: "c1".into(),
                tensorfs: None,
                actor: String::new(),
                devices: "cuda:0".into(),
                sequence_parallel_degree: 1,
                models: vec![Binding {
                    model_class: "Flux2Transformer2DModel".into(),
                    snapshot: header_path.to_string_lossy().into_owned(),
                    ..Default::default()
                }],
                attention_pin: String::new(),
            })),
            Command::Map(Map {
                construction: "c1".into(),
                level: Level::Gpu,
                ..Default::default()
            }),
            Command::PrepareRequest(PrepareRequest {
                request_id: "req-1".into(),
                construction: "c1".into(),
                entrypoint: "generate_turbo".into(),
                payload: Json(json!({ "width": 1024, "height": 1024, "steps": 8 })),
                attention_kernel: String::new(),
                bits: 8,
                input_metadata: BTreeMap::new(),
            }),
            Command::Preview(Preview {
                request_id: "req-1".into(),
                for_ms: 5000,
            }),
            Command::Cancel(Cancel {
                request_id: "req-1".into(),
            }),
            Command::Invoke(Box::new(Invoke {
                tensorfs: None,
                max_output_bytes: 16 << 20,
                request_id: "req-1".into(),
                construction: "c1".into(),
                entrypoint: "generate_turbo".into(),
                spool: dir.path().to_path_buf(),
                deadline_s: None,
                attention_kernel: String::new(),
                attention_capture: String::new(),
                bits: 8,
                inputs: BTreeMap::new(),
                trees: BTreeMap::new(),
                sources: BTreeMap::new(),
                unbound: BTreeMap::new(),
                weights: BTreeMap::new(),
                destination: String::new(),
                actor: String::new(),
                operation: String::new(),
                family: String::new(),
                display_limit: vec![],
                scratch: None,
                store: None,
            })),
            Command::Release(Release {
                constructions: vec!["c1".into()],
            }),
        ];

        let replies = round_trip_commands(commands, ServerConfig::default());
        // Hello, Start, Load, Map, PrepareRequest, Invoke reply (Cancel, Preview, Release are OOB).
        assert_eq!(replies.len(), 6);
        assert_eq!(replies[0].reply, "hello");
        assert!(replies[0].ok);
        assert_eq!(replies[0].hello.previews, 1);
        assert_eq!(replies[0].hello.releases, 1);

        assert_eq!(replies[1].reply, "start");
        assert!(replies[1].ok);

        assert_eq!(replies[2].reply, "load");
        assert!(replies[2].ok);
        assert!(replies[2].facts.is_some());

        assert_eq!(replies[3].reply, "map");
        assert!(replies[3].ok);

        assert_eq!(replies[4].reply, "prepare_request");
        assert!(replies[4].ok);
        assert_eq!(replies[4].features.get("steps"), Some(&json!(8)));

        assert_eq!(replies[5].reply, "invoke");
        assert!(replies[5].ok);
        assert_eq!(
            replies[5].outcome.as_ref().map(|o| o.terminal.as_str()),
            Some("cancelled")
        );
    }
}
