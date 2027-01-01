//! Engine ↔ executor seam: the commands Engine sends a native executor, the replies, progress
//! and requests the executor sends back, and Engine's answers. One definition for both sides.
//!
//! Declared optional fields take their defaults; required fields fail by name and an unknown
//! command is refused.
#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
use std::{collections::BTreeMap, path::PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

mod cuda_fault;
pub use cuda_fault::{
    CUDA_CONTEXT_POISONED_CODE, frame_cuda_poisoned_reason, is_frame_cuda_poisoned,
    is_sticky_cu_result, is_sticky_cuda_fault,
};
mod shortage;
pub use shortage::{Memory, ShortAt, Shortage, whole_mib};
mod staged_inputs;
pub use staged_inputs::{
    INPUT_NOT_STAGED_CODE, StagedInputError, StagedInputs, parse_sha256_digest,
};

/// The result document's spool name.
pub const RESULT_DOCUMENT: &str = "result.canonical";

/// Payloads strictly below this threshold (`4 MiB`) travel inline in memory on RPC frames
/// (`ResultRef.inline_json`, `Output.inline_bytes_b64`, `InputFile.inline_bytes_b64`) without
/// creating per-run disk spools (`cl-1495`). Larger media (`>= 4 MiB`) lives in Engine's
/// anonymous `memfd`/shm `BlobStore`.
pub const INLINE_RESULT_MAX_BYTES: usize = 4 * 1024 * 1024;

/// Not a size rule: the most one length prefix may make a reader allocate, on the executor seam
/// (matching Engine's `seam::MAX_FRAME` and Runtime's `seam.MAX_FRAME`).
pub const MAX_FRAME: usize = 256 * 1024 * 1024;

/// Third-party environment variable names that Engine's launch seal imposes on an executor and
/// verifies in its `hello` reply (`Hello::sealed`). Cozy's own paths (`--home`, `--kernel-cache`,
/// `--tensorfs-store`, `--local-origins`, `--sidecar`, `--metallib`) pass on argv.
pub const SEALED_ENV_NAMES: &[&str] = &[
    "CUDA_VISIBLE_DEVICES",
    "CUDA_DEVICE_ORDER",
    "OMP_NUM_THREADS",
    "TMPDIR",
    "CUDA_CACHE_PATH",
    "NCCL_GRAPH_REGISTER",
    "NCCL_LOCAL_REGISTER",
    "NCCL_RUNTIME_CONNECT",
    "NCCL_NVLS_ENABLE",
];

/// Reads one 4-byte big-endian length-prefixed frame body from `reader`.
///
/// Returns `Ok(None)` on a clean EOF between frames; mid-frame EOF returns
/// [`std::io::ErrorKind::UnexpectedEof`]. Rejects lengths outside `1..=MAX_FRAME` without
/// pre-allocating more than 1 MiB upfront.
pub fn read_frame<R: std::io::Read>(mut reader: R) -> std::io::Result<Option<Vec<u8>>> {
    let mut header = [0u8; 4];
    loop {
        match reader.read(&mut header[..1]) {
            Ok(0) => return Ok(None),
            Ok(_) => break,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    reader.read_exact(&mut header[1..])?;
    let length = u32::from_be_bytes(header) as usize;
    if length == 0 || length > MAX_FRAME {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("frame length {length} outside 1..={MAX_FRAME}"),
        ));
    }
    let mut bytes = Vec::with_capacity(length.min(1 << 20));
    std::io::Read::read_to_end(&mut std::io::Read::take(&mut reader, length as u64), &mut bytes)?;
    if bytes.len() < length {
        return Err(std::io::ErrorKind::UnexpectedEof.into());
    }
    Ok(Some(bytes))
}

/// Writes one 4-byte big-endian length-prefixed JSON frame for `value` to `writer` and flushes.
pub fn write_frame<W: std::io::Write, T: Serialize + ?Sized>(
    mut writer: W,
    value: &T,
) -> std::io::Result<()> {
    let bytes = serde_json::to_vec(value)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?;
    write_frame_bytes(&mut writer, &bytes)?;
    writer.flush()
}

/// Writes raw frame `bytes` with a 4-byte big-endian length prefix to `writer` in a single
/// `write_all` call so synchronized shared writers (`Mutex<W>`) never interleave a length prefix
/// and frame body across threads.
pub fn write_frame_bytes<W: std::io::Write>(mut writer: W, bytes: &[u8]) -> std::io::Result<()> {
    if bytes.is_empty() || bytes.len() > MAX_FRAME {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("a {} B frame is outside 1..={MAX_FRAME} B", bytes.len()),
        ));
    }
    let mut framed = Vec::with_capacity(4 + bytes.len());
    framed.extend_from_slice(&(bytes.len() as u32).to_be_bytes());
    framed.extend_from_slice(bytes);
    writer.write_all(&framed)
}

// --------------------------------------------------------------------------- Option B identity & protocol types

/// Machine-global monotonic job identifier assigned by `Engine::NodeScheduler` (`cl-1443`). Its text (`job-7`) is the
/// `request_id` of every command, frame and reply between the engine and its workers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct JobId(pub u64);

impl std::fmt::Display for JobId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "job-{}", self.0)
    }
}

/// Explicit machine-local vault/project scope identifier (`cl-1443`), eliminating ambient TLS scope.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ScopeId(pub u32);

impl std::fmt::Display for ScopeId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "scope-{}", self.0)
    }
}

/// Monotonic per-job execution attempt identifier (`cl-1443` / `cl-1445`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct AttemptId(pub u64);

impl std::fmt::Display for AttemptId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "attempt-{}", self.0)
    }
}

/// Canonical physical GPU identity (NVML UUID, e.g. `"GPU-..."`, `cl-1444`).
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PhysicalGpuId(pub String);

impl PhysicalGpuId {
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl std::fmt::Display for PhysicalGpuId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// NCCL bootstrap lease material distributed by `NodeScheduler` from the gang's rank-0 worker
/// (`cl-1444`, Owner decision D2 2026-12-18).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct NcclBootstrap {
    #[serde(skip_serializing_if = "is_zero")]
    pub comm_id: u64,
    pub comm_generation: u64,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub gang_gpus: Vec<PhysicalGpuId>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub ordered_physical_ranks: Vec<u32>,
    pub rank: u32,
    pub world_size: u32,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub unique_id_b64: String,
}
impl NcclBootstrap {
    pub fn effective_comm_id(&self) -> u64 { if self.comm_id != 0 { self.comm_id } else { self.comm_generation } }
}

/// Sub-step execution heartbeat emitted during slow low-VRAM block/tile streaming (`cl-1443`) so
/// legitimate 6 GiB video steps are never false-positive killed by a wall-clock watchdog.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SubstepProgress {
    /// Sub-step counter family (`"block"`, `"vae_tile"`, `"stream_page"`).
    #[serde(skip_serializing_if = "String::is_empty")]
    pub kind: String,
    pub done: u64,
    pub total: u64,
    #[serde(skip_serializing_if = "is_zero")]
    pub pages_streamed: u64,
}

/// Authoritative per-GPU residency & VRAM/host-memory snapshot pushed via `Event::ResidencyReport`
/// after every state transition (`cl-1443`, `var-047`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct GpuResidency {
    pub gpu: PhysicalGpuId,
    pub local_ordinal: u32,
    pub worker_incarnation: u64,
    pub nvml_free_bytes: u64,
    pub varena_reclaimable_bytes: u64,
    pub varena_pinned_bytes: u64,
    /// Communicator VRAM debited outside `varena` (`ncclCommMemStats`, `var-047`).
    #[serde(skip_serializing_if = "is_zero")]
    pub nccl_comm_bytes: u64,
    /// Host RAM currently consumed by this worker against its scheduler-issued host credit.
    #[serde(skip_serializing_if = "is_zero")]
    pub host_ram_used_bytes: u64,
    /// How much of its host RAM is saved chats of models that aren't on the GPU (cr-663): the first that [`Command::GiveBackRam`] takes.
    #[serde(skip_serializing_if = "is_zero")]
    pub saved_chats_bytes: u64,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub resident_models: Vec<ResidentModel>,
    /// `true` when emitted from a quiescent (between-invoke) executor point (`Load`, `Map`,
    /// `Release`, post-`Invoke`) where `varena_reclaimable_bytes` includes full idle model
    /// residency; `false` for live mid-invoke reports.
    #[serde(skip_serializing_if = "is_false")]
    pub quiescent: bool,
    /// `true` when `varena::GpuMemoryManager::is_poisoned()` (or device CUDA poison) is latched
    /// on this GPU, signalling `NodeScheduler` to kill and respawn the worker instead of
    /// stranding the GPU queue.
    #[serde(skip_serializing_if = "is_false")]
    pub varena_poisoned: bool,
}

// --------------------------------------------------------------------------- commands

/// One command to an executor, tagged by `cmd`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum Command {
    Hello,
    Start(Start),
    Load(Box<Load>),
    PrepareRequest(PrepareRequest),
    /// Discard a queued preparation; consumed out of band, without a reply.
    Cancel(Cancel),
    /// Cooperative request to pause an active invocation at its next natural step boundary
    /// and exit cleanly with `Outcome.terminal == "paused"` (`cr-497`).
    Yield(Yield),
    Invoke(Box<Invoke>),
    /// Warming: the loaded construction's models at `level`, nothing run.
    Map(Map),
    /// A client watches a call's previews (`author.preview`); consumed out of band, without a
    /// reply. Sent only to an executor whose hello says `previews`.
    Preview(Preview),
    /// Constructions no call of its needs go (tfs-303); consumed out of band, without a reply. Sent
    /// only to an executor whose hello says `releases`.
    Release(Release),
    /// Other programs need the computer's RAM: saved chats go at once (`GpuResidency::saved_chats_bytes`), then a running call gives
    /// some back before its next step and goes on slower; consumed out of band, without a reply. What came back shows in what its
    /// process holds.
    GiveBackRam(GiveBackRam),
    /// Update the worker's live software VRAM cap for elastic VRAM shrinking and expansion.
    /// Consumed out-of-band without killing or pausing active invocations; applied immediately when
    /// idle or at the next safe step boundary during active inference, emitting
    /// [`Event::VramCapApplied`] once committed.
    SetVramCap(SetVramCap),
    /// Evict all in-memory transient caches (Tier-0 stage memo, pre-encode cache, queued
    /// project-scoped preparations) associated with an encrypted/private project when that
    /// project locks or closes (`cl-1416` / RB-3). They go at once, and what the call that runs still has goes after it, with the reply.
    ForgetProject(ForgetProject),
    /// Ask the gang's rank-0 worker to mint an NCCL unique ID (`ncclGetUniqueId`, Owner decision
    /// D2 2026-12-18). Keeps `Engine::NodeScheduler` 100% zero-CUDA / zero-libnccl.
    MintNcclUniqueId(MintNcclUniqueId),
    /// Initialize and eagerly warm/connect a cached per-gang NCCL communicator on this rank
    /// (`cl-1444`, Owner decision D2 2026-12-18). Serialized one gang at a time by `NodeScheduler`.
    InitNcclComm(InitNcclComm),
    /// Abort and invalidate an affected NCCL communicator after peer EOF/fault (`cl-1444`),
    /// invalidating captured collectives on this communicator while keeping disjoint groups hot.
    AbortNcclComm(AbortNcclComm),
    /// Attach an Engine-owned read-only shared host weight slab (`tfs-316`, `cl-1443`).
    /// The OS slab handle/fd immediately follows this frame via `platform::shm::send_slab_fd`.
    AttachSharedWeightSlab(AttachSharedWeightSlab),
    /// Detach a previously attached read-only shared host weight slab (`tfs-316`, `cl-1443`).
    DetachSharedWeightSlab(DetachSharedWeightSlab),
}

impl Command {
    /// Every `cmd` Engine sends.
    pub const NAMES: [&'static str; 18] = [
        "hello",
        "start",
        "load",
        "prepare_request",
        "cancel",
        "yield",
        "invoke",
        "map",
        "preview",
        "release",
        "give_back_ram",
        "set_vram_cap",
        "forget_project",
        "mint_nccl_unique_id",
        "init_nccl_comm",
        "abort_nccl_comm",
        "attach_shared_weight_slab",
        "detach_shared_weight_slab",
    ];

    /// One command from its wire bytes. An unknown member is ignored and a missing one takes its
    /// default; the error names a needed member's path (`spool`, `bits`) or an unknown `cmd`.
    pub fn decode(data: &[u8]) -> Result<Command, String> {
        fn one<T: serde::de::DeserializeOwned>(fields: Value) -> Result<T, String> {
            serde_path_to_error::deserialize(fields).map_err(|e| misread_at(&e))
        }
        let fields: Value = serde_json::from_slice(data).map_err(|e| e.to_string())?;
        let cmd = fields.get("cmd").and_then(Value::as_str).unwrap_or_default().to_owned();
        Ok(match cmd.as_str() {
            "hello" => Command::Hello,
            "start" => Command::Start(one(fields)?),
            "load" => Command::Load(Box::new(one(fields)?)),
            "prepare_request" => Command::PrepareRequest(one(fields)?),
            "cancel" => Command::Cancel(one(fields)?),
            "yield" => Command::Yield(one(fields)?),
            "invoke" => Command::Invoke(Box::new(one(fields)?)),
            "map" => Command::Map(one(fields)?),
            "preview" => Command::Preview(one(fields)?),
            "release" => Command::Release(one(fields)?),
            "give_back_ram" => Command::GiveBackRam(one(fields)?),
            "set_vram_cap" => Command::SetVramCap(one(fields)?),
            "forget_project" => Command::ForgetProject(one(fields)?),
            "mint_nccl_unique_id" => Command::MintNcclUniqueId(one(fields)?),
            "init_nccl_comm" => Command::InitNcclComm(one(fields)?),
            "abort_nccl_comm" => Command::AbortNcclComm(one(fields)?),
            "attach_shared_weight_slab" => Command::AttachSharedWeightSlab(one(fields)?),
            "detach_shared_weight_slab" => Command::DetachSharedWeightSlab(one(fields)?),
            other => return Err(format!("unknown command `{other}`")),
        })
    }

    /// Its `cmd`: what its reply names.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Hello => "hello",
            Self::Start(_) => "start",
            Self::Load(_) => "load",
            Self::PrepareRequest(_) => "prepare_request",
            Self::Cancel(_) => "cancel",
            Self::Yield(_) => "yield",
            Self::Invoke(_) => "invoke",
            Self::Map(_) => "map",
            Self::Preview(_) => "preview",
            Self::Release(_) => "release",
            Self::GiveBackRam(_) => "give_back_ram",
            Self::SetVramCap(_) => "set_vram_cap",
            Self::ForgetProject(_) => "forget_project",
            Self::MintNcclUniqueId(_) => "mint_nccl_unique_id",
            Self::InitNcclComm(_) => "init_nccl_comm",
            Self::AbortNcclComm(_) => "abort_nccl_comm",
            Self::AttachSharedWeightSlab(_) => "attach_shared_weight_slab",
            Self::DetachSharedWeightSlab(_) => "detach_shared_weight_slab",
        }
    }
}

/// Bring the executor up before any Load: its GPUs, its package and what its attempts may call.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Start {
    /// The session's GPUs; empty runs on the CPU and never opens CUDA.
    #[serde(default)]
    pub devices: String,
    #[serde(default)]
    pub application: String,
    #[serde(default)]
    pub package_interface: PathBuf,
    /// What its attempts may call: the Runtime installs their callers before it imports the
    /// package and brokers each attempt's calls.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub call_interfaces: Vec<CallInterface>,
    /// Each constructed slot's checkpoint, so the Runtime schedules fetches before it imports.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub constructions: Vec<Construction>,
    /// Its stage memo tiers, when the machine memoizes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memo: Option<MemoSettings>,
    /// Development only (the machine's `gpu_memory_limit`, never a user setting): each GPU is a
    /// card of this many bytes, the executor's memory budget, to test constrained VRAM.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_memory_limit: Option<u64>,
    /// External GPU arbiter lease VRAM cap in bytes for this rank (`None` when not running under
    /// an external arbiter lease). Carried separately from `display_limit` so fluctuating desktop
    /// display headroom never triggers CUDA graph invalidation or warm-model eviction on `Start`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub external_vram_cap_bytes: Option<u64>,
    /// The machine's mode: idle memory yields to foreign programs too. Peers donate either way.
    #[serde(default)]
    pub shared: bool,
    /// Each GPU's limit while it drives this computer's display, in the session's device order:
    /// its total less what the display keeps free at the driver (0: it drives none; empty: none
    /// does). The development `gpu_memory_limit` holds where it is lower.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub display_limit: Vec<u64>,
    /// Optional path to a sandboxed WebAssembly Component Model package (`module.wasm`) hosted by
    /// `gpu-worker` via `wasmtime`. When set, invocations execute inside the Wasm sandbox.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wasm_module: Option<PathBuf>,
    /// Expected lowercase 64-hex SHA-256 digest of `wasm_module`. When set, `gpu-worker`
    /// verifies the bytes before compiling the component and refuses any mismatch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wasm_sha256: Option<String>,
}

impl Default for Start {
    fn default() -> Self {
        Self {
            devices: String::new(),
            application: String::new(),
            package_interface: PathBuf::new(),
            call_interfaces: Vec::new(),
            constructions: Vec::new(),
            memo: None,
            gpu_memory_limit: None,
            external_vram_cap_bytes: None,
            shared: false,
            display_limit: Vec::new(),
            wasm_module: None,
            wasm_sha256: None,
        }
    }
}

/// Construct a construction's models and register their weights.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Load {
    pub construction: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tensorfs: Option<TensorFSOptions>,
    /// The request's signer: the Runtime keeps its bearer per signer and endpoint.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub actor: String,
    #[serde(default)]
    pub devices: String,
    /// Its model slots, one or several (H3 turbo: base + refiner). A call that constructs nothing
    /// sends one weightless binding.
    pub models: Vec<Binding>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub attention_pin: String,
    /// Store lease IDs granted by Engine's single-writer store for checkpoints loaded by this
    /// construction (`tfs-315`). Workers track and echo active leases in [`Hello::active_leases`].
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub store_leases: Vec<String>,
}

/// Resolve one request before entry and keep it for its Invoke; no device is touched.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PrepareRequest {
    pub request_id: String,
    pub construction: String,
    pub entrypoint: String,
    pub payload: Json,
    /// Checked before entry, so a bad pin is the request's refusal, not a fault.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub attention_kernel: String,
    /// The request's weight precision (16, 8 or 4; 0: the rules choose).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub bits: u32,
    /// File inputs by field path (identity only; the bytes arrive with Invoke).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub input_metadata: BTreeMap<String, InputMetadata>,
    /// Optional encrypted/private project identifier isolating transient caches (`cl-1416` / RB-3).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project_scope: Option<String>,
}

/// A client watches call `request_id`'s previews for the next `for_ms`: its executor makes them
/// until then (cr-282).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Preview {
    pub request_id: String,
    pub for_ms: u64,
}

/// Loaded constructions the machine's disk needs the room of and no call of this executor's runs on: they go, their
/// models' store holds and open chunk files with them, and a later call on one loads it anew (tfs-303).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Release {
    pub constructions: Vec<String>,
}

/// A request to stop, by its id: a queued preparation is discarded, a running invoke stops at its next
/// cancellation point and replies.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Cancel {
    pub request_id: String,
}

/// Cooperative request to pause an active invocation at its next natural step boundary
/// and exit cleanly with `Outcome.terminal == "paused"` (`cr-497`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Yield {
    pub request_id: String,
    /// Optional monotonic attempt fencing ID matching [`Invoke::attempt_id`].
    /// When present, prevents a late `Yield` from attempt `N` from falsely pausing a resumed
    /// attempt `N + 1` that reuses the same `request_id`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attempt_id: Option<AttemptId>,
}

/// How much RAM to give back. It replaces what was asked for before.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GiveBackRam {
    pub bytes: u64,
    /// How much of it even if the call gets many times slower.
    #[serde(default)]
    pub needed: u64,
}

/// Live software VRAM cap update sent out-of-band to a worker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SetVramCap {
    /// New per-GPU software VRAM ceiling in bytes (`0` clears the software cap).
    pub gpu_memory_limit: u64,
    /// Optional monotonic sequence number echoed back in `Event::VramCapApplied`.
    #[serde(skip_serializing_if = "is_zero")]
    pub cap_seq: u64,
}

/// Request the gang's rank-0 worker to mint an NCCL unique ID (`cl-1444`, Owner decision D2).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct MintNcclUniqueId {
    #[serde(skip_serializing_if = "is_zero")]
    pub comm_id: u64,
    pub gang_gpus: Vec<PhysicalGpuId>,
    pub comm_generation: u64,
    pub worker_incarnation: u64,
}
impl MintNcclUniqueId {
    pub fn effective_comm_id(&self) -> u64 { if self.comm_id != 0 { self.comm_id } else { self.comm_generation } }
}

/// Initialize and warm-connect an independent per-gang NCCL communicator on this rank
/// (`cl-1444`, Owner decision D2).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct InitNcclComm {
    #[serde(skip_serializing_if = "is_zero")]
    pub comm_id: u64,
    pub gang_gpus: Vec<PhysicalGpuId>,
    pub comm_generation: u64,
    pub rank: u32,
    pub world_size: u32,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub ordered_physical_ranks: Vec<u32>,
    pub unique_id_b64: String,
    pub worker_incarnation: u64,
}
impl InitNcclComm {
    pub fn effective_comm_id(&self) -> u64 { if self.comm_id != 0 { self.comm_id } else { self.comm_generation } }
}

/// Abort and destroy an affected NCCL communicator after peer loss/fault (`cl-1444`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct AbortNcclComm {
    #[serde(skip_serializing_if = "is_zero")]
    pub comm_id: u64,
    pub gang_gpus: Vec<PhysicalGpuId>,
    pub comm_generation: u64,
    pub worker_incarnation: u64,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub reason: String,
}
impl AbortNcclComm {
    pub fn effective_comm_id(&self) -> u64 { if self.comm_id != 0 { self.comm_id } else { self.comm_generation } }
}

/// Attach an Engine-owned read-only shared host weight slab (`tfs-316`, `cl-1443`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct AttachSharedWeightSlab {
    pub slab_id: String,
    pub digest: String,
    pub byte_len: u64,
    #[serde(skip_serializing_if = "is_zero")]
    pub worker_incarnation: u64,
}

/// Detach a previously attached read-only shared host weight slab (`tfs-316`, `cl-1443`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct DetachSharedWeightSlab {
    pub slab_id: String,
    #[serde(skip_serializing_if = "is_zero")]
    pub worker_incarnation: u64,
}

/// Run one prepared request in its own spool, with its inputs, checkpoints and output allowances.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Invoke {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tensorfs: Option<TensorFSOptions>,
    /// Retained asset capacity derived from the installed result schema.
    #[serde(default = "max_output_bytes")]
    pub max_output_bytes: u64,
    pub request_id: String,
    pub construction: String,
    pub entrypoint: String,
    pub spool: PathBuf,
    #[serde(default)]
    pub deadline_s: Option<f64>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub attention_kernel: String,
    /// Dev-only: what the Runtime's attention capture records (a JSON spec); empty: nothing.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub attention_capture: String,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub bits: u32,
    /// File inputs by field path: read-only copies in this call's spool.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub inputs: BTreeMap<String, InputFile>,
    /// Input trees by reference: (read-only directory, manifest digest).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub trees: BTreeMap<String, (PathBuf, String)>,
    /// Each `Weights[M]` parameter's checkpoint (`sha256:<hex>`, its header), which the Runtime
    /// opens from the store itself.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub sources: BTreeMap<String, String>,
    /// How strongly those of them that are LoRAs are applied, where the request says it.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub strengths: BTreeMap<String, f64>,
    /// Each on-demand model parameter that bound no checkpoint, and what reading it fails with:
    /// a code, and one line naming the slot, its model and why (xs-186).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub unbound: BTreeMap<String, (String, String)>,
    /// The weights outputs this attempt may write, and each one's granted new bytes.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub weights: BTreeMap<String, u64>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub destination: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub actor: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub operation: String,
    /// The family whose GPUs its calls share: while it waits on a child call it yields under
    /// this name, so the child is admitted beside it.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub family: String,
    /// Start's `display_limit` as the display uses it now, read again for each request.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub display_limit: Vec<u64>,
    /// This call's own folder inside its project (the machine's for a call of none), cl-984. While it runs, the
    /// executor's temporary files, working directory, HOME and stdout/stderr are `tmp/`, `work/`, `home/`, `stdout.log`
    /// and `stderr.log` there; `work/`, `tmp/` and `home/` go after it. None: the executor's own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scratch: Option<PathBuf>,
    /// The TensorFS store this call writes its weights outputs to; none: the executor's. Its sources are read from the
    /// machine's model store.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub store: Option<PathBuf>,
    /// Single source of truth for executor-visible logical CUDA ordinals targeted by this invoke
    /// (matching the executor's `CUDA_VISIBLE_DEVICES` mask, e.g. `[0]`, `[1]`, `[0, 1]`).
    /// Empty only for CPU / deviceless entrypoints (`accelerator == false`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub target_devices: Vec<i32>,
    /// Optional encrypted/private project identifier isolating Tier-0 stage memo and pre-encode
    /// caches (`cl-1416` / RB-3).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project_scope: Option<String>,
    /// Monotonic attempt ID for fencing retries/preemption (`cl-1443` / `cl-1445`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attempt_id: Option<AttemptId>,
    /// Explicit machine-local vault/project scope ID (`cl-1443`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope_id: Option<ScopeId>,
    /// Expected target worker incarnation; worker rejects stale launches (`cl-1444`).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub worker_incarnation: u64,
    /// Authoritative physical GPU ordinals assigned to this invocation (`cl-1443`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gpus: Vec<u32>,
    /// Communicator generation required for multi-GPU gang collectives (`cl-1444`).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub group_generation: u64,
    /// Optional per-device VRAM budget granted for this invocation (`cl-1443`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_budget: Option<u64>,
    /// Scheduler-issued host-RAM credit covering pinned caches, staging rings, and working sets
    /// against the single node-wide host budget (`cl-1443`, Owner decision D2 2026-12-18).
    /// `None` means absent/legacy (no explicit override); `Some(0)` is an explicit zero-byte grant.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_ram_credit_bytes: Option<u64>,
    /// Optional NCCL communicator bootstrap lease for multi-GPU gangs (`cl-1444`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nccl_bootstrap: Option<NcclBootstrap>,
    /// Store lease IDs granted by Engine's single-writer store for any per-invoke checkpoints
    /// (`Invoke.sources`) mapped during this invocation (`tfs-315`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub store_leases: Vec<String>,
    /// Rank 0 goes on with a paused call (`cr-497`): the state it paused with immediately follows this frame via
    /// `platform::shm::send_slab_fd`, and front-end encoding is skipped.
    #[serde(default, skip_serializing_if = "is_false")]
    pub resume_checkpoint: bool,
}

/// Warm a loaded construction at `level`; with a `payload`, also prepare its entrypoint's program.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Map {
    pub construction: String,
    #[serde(default)]
    pub level: Level,
    #[serde(default)]
    pub request_id: String,
    #[serde(default)]
    pub entrypoint: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub payload: Option<Json>,
    /// Its on-demand models (by parameter) built first, as a call's first read of each would build it, then warmed with the
    /// rest: those a predicted request needs (cl-1123). An executor before this builds none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub build: Vec<String>,
}

/// What a warmed construction's models hold: `gpu` is warm and fills free room now, `ram`
/// leaves its resident pages idle.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Level {
    #[default]
    Gpu,
    Ram,
}

/// Authoritative post-command residency tier reported by an executor for one construction or
/// runtime-owned sidecar model (`#4474`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidencyTier {
    /// Model weights currently mapped in GPU VRAM.
    #[default]
    Gpu,
    /// Model weights demoted to Host RAM (0 GPU VRAM, fast PCIe reload).
    Ram,
    /// Construction metadata remains loaded in the executor (no `Command::Load` required),
    /// but its weights were evicted to Cold/NVMe and are neither VRAM-warm nor host-RAM-warm.
    Cold,
}

/// One construction's (or runtime-owned sidecar's) authoritative residency on a physical GPU,
/// carried in [`Frame::resident_models`] on `load`/`map`/`invoke` replies so Engine reconciles
/// `Session::loaded` and `Pool::levels` against in-process demotions and evictions (`#4474`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ResidentModel {
    /// Construction key as Engine passed it in `Load::construction`.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub construction: String,
    /// Physical GPU ordinal (within this executor's visible CUDA devices) holding this entry.
    pub gpu: u32,
    /// Authoritative residency tier (`gpu`, `ram`, or `cold`).
    pub tier: ResidencyTier,
    /// True when the executor unloaded the construction handle (`Map(Ram)` into
    /// `pinned_host_cache`), so Engine must send `Command::Load` again before invoking it while
    /// still advertising its Host-RAM residency tier.
    #[serde(skip_serializing_if = "is_false")]
    pub needs_load: bool,
    /// Letting go of it gives the computer RAM back (cr-514): it is parked there, keeps the weights a LoRA was worked
    /// into there, or its GPU has no memory of its own.
    #[serde(skip_serializing_if = "is_false")]
    pub holds_ram: bool,
    /// What its weights hold of that GPU's memory now: less than when it ran, once it gave room to another (cr-745). None: it's running, or
    /// nobody can say.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vram_bytes: Option<u64>,
    /// The loaded session it runs in, alike for all that share one, such as a model with and without a LoRA: what it holds is there once.
    /// It holds within one report. 0: not told.
    pub session: u64,
}

/// Evict all in-memory transient caches associated with an encrypted/private project
/// (`Command::ForgetProject`, `cl-1416` / RB-3).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ForgetProject {
    pub project: String,
}

/// A checkpoint whose header lives only in Engine's memory (an adapter view composed by
/// reference): the executor opens it from these bytes (`tensorfs.view`), never from the store.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct View {
    /// The cozytensors header, base64.
    pub header: String,
    /// The objects it cites that no store holds (its graph), base64.
    pub own: Vec<String>,
    /// The checkpoint it was composed from (`sha256:<hex>`), as Engine knows it.
    pub base: String,
}

/// One model's construction: where its weights are and how to fill them. A weightless binding
/// names only its package.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Binding {
    pub application: String,
    pub package_interface: String,
    /// `<fn>.models.<param>`
    pub model_binding_path: String,
    pub model_parameter_name: String,
    /// The components it loads, in its declared order.
    pub components: Vec<String>,
    pub store: String,
    /// Its checkpoint (`sha256:<hex>`, its header), which holds every component.
    pub snapshot: String,
    /// The exact commit tree (`sha256:<hex>`) that resolved `snapshot`, when known, so commit
    /// side-file tables (`tables/index.json`) are bound to the resolved commit rather than
    /// guessed from store refs (`tfs-313` / TV-2).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tree: Option<String>,
    pub package: String,
    pub model: String,
    /// `snapshot` as a view, when it is one: set only on the Load sent, never planned.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub view: Option<View>,
    /// A group's placeable components and the GPU that keeps each, an index within the group
    /// (0: GPU 0, the serial scope's; g: GPU g keeps it resident for the group), decided by
    /// Engine at Load.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub homes: BTreeMap<String, u32>,
}

/// An executor's stage memo tiers (`memo: stage/1`): its in-memory tier (-1: its own default;
/// 0: off) and the largest entry the machine keeps (0: that tier off).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MemoSettings {
    pub process_bytes: i64,
    pub entry_bytes: u64,
}
impl Default for MemoSettings {
    fn default() -> Self {
        Self { process_bytes: -1, entry_bytes: 0 }
    }
}

/// One constructed model slot of a session: its checkpoint and the components it uses.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Construction {
    /// `<fn>.models.<param>`
    pub path: String,
    /// `sha256:<hex>`
    pub manifest: String,
    /// The slot's `components=`; empty is every component.
    #[serde(default)]
    pub components: Vec<String>,
}

/// One callable an attempt may call: its own package's, a built-in's, or another installed package's.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CallInterface {
    pub module: String,
    pub export: String,
    /// Canonical `org/name` package identifier owning this callable (`cl-1497`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub package: String,
    /// Canonical 16-hex wire-schema compatibility hash (`cl-1497`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub schema_hash: String,
    #[serde(default, rename = "self")]
    pub self_call: bool,
    /// A Runtime built-in surface (`operations`): the Runtime binds it from its own code.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub builtin: Option<String>,
}

/// One file input's identity, before its bytes are granted.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InputMetadata {
    pub input_id: String,
    pub media_type: String,
    pub digest: String,
    pub length: u64,
    #[serde(default)]
    pub order: u64,
}

/// One verified input file in the attempt's own spool, inline frame payload, or Engine `BlobStore`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct InputFile {
    pub local: PathBuf,
    pub media_type: String,
    pub digest: String,
    pub length: u64,
    #[serde(default)]
    pub order: u64,
    /// Optional inline base64 payload for small `< 4 MiB` inputs (`cl-1495`), avoiding disk staging.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inline_bytes_b64: Option<String>,
    /// Optional engine `BlobStore` digest (`sha256:<hex>`) when backed by zero-copy shared memory (`cl-1495`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub blob_id: String,
}

// --------------------------------------------------------------------------- the executor's frames

/// A frame the executor sends unasked; a command reply has `event: None`.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Event {
    Progress,
    Request,
    /// Authoritative post-transition VRAM/residency/host-RAM snapshot (`cl-1443`).
    ResidencyReport,
    /// Rank-0 worker minted an NCCL unique ID for a new gang communicator (`cl-1444`, D2).
    NcclUniqueIdMinted,
    /// Worker finished nonblocking NCCL communicator init & eager connect (`cl-1444`, `var-047`).
    NcclCommReady,
    /// Worker failed NCCL communicator init (`cl-1444`) so `NodeScheduler` releases reservations and pumps queued inits.
    NcclInitFailed,
    /// Worker completed `ncclCommAbort` and invalidated captured collectives (`cl-1444`).
    NcclCommAborted,
    /// Worker committed a live [`Command::SetVramCap`] update.
    VramCapApplied,
    #[serde(other)]
    Unknown,
}

/// Typed execution phase carried on `Event::Progress` frames so `NodeScheduler` gates Tier 1
/// co-residency and Tier 2 preemption without substring matching (`cl-1443`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StagePhase {
    Encode,
    Denoise,
    #[serde(alias = "decode", alias = "peak_vram")]
    PeakDecode,
    #[serde(other)]
    Unknown,
}

impl StagePhase {
    /// Returns `true` when this phase represents a peak-VRAM spike (VAE decode / upscaling /
    /// muxing) during which Tier 1 co-residency and Tier 2 preemption must defer.
    pub fn is_peak(self) -> bool {
        matches!(self, Self::PeakDecode)
    }

    /// Returns `true` when this phase supports cooperative step-boundary Tier 2 yielding.
    pub fn is_yieldable(self) -> bool {
        matches!(self, Self::Denoise)
    }
}

/// What a `progress` frame carries: a progress update, a retained `log` observation or a preview.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Progress,
    /// A `progress` event carrying a retained `log` observation (`Telemetry.log`).
    Log,
    /// A `progress` event carrying a preview (`author.preview`): its `preview`.
    Preview,
    /// A `progress` event carrying words a text output made (`vlm`, xs-209): its `text`.
    Text,
    #[default]
    #[serde(other)]
    Unknown,
}

/// Compiled-in, truthful multi-GPU capability reported by `gpu-worker` in [`Hello`].
/// Derived strictly from registered multi-rank implementations, never from static JSON manifests.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ParallelCapability {
    /// Canonical model family (`"minimax-h3"`, `"minimax-h3-image"`, `"ltx25"`, `"kandinsky-6"`).
    pub family: String,
    /// Supported entrypoints within `family` (e.g. `["generate", "fl2va_segment", "ref2va_segment"]`).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub entrypoints: Vec<String>,
    /// Exact degrees this compiled runtime can execute (e.g. `[1, 2, 4, 7, 8]`).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub supported_degrees: Vec<u32>,
    /// Minimum total sequence tokens before Ulysses is worthwhile on NVLink/NVSwitch.
    #[serde(skip_serializing_if = "is_zero")]
    pub min_tokens_nvlink: usize,
    /// Minimum total sequence tokens before Ulysses is worthwhile on PCIe Gen4/5.
    #[serde(skip_serializing_if = "is_zero")]
    pub min_tokens_pcie: usize,
}

/// An executor's `hello` reply: who it is, its versions and its seal.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Hello {
    #[serde(skip_serializing_if = "String::is_empty")]
    pub transport_challenge: String,
    #[serde(skip_serializing_if = "is_zero")]
    pub pid: u32,
    #[serde(skip_serializing_if = "is_zero")]
    pub ppid: u32,
    #[serde(skip_serializing_if = "is_zero")]
    pub pgid: u32,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub runtime_version: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub tensorfs_version: String,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub sealed: BTreeMap<String, String>,
    /// It takes `preview` (cr-282): 1; 0 for an executor that makes none.
    #[serde(skip_serializing_if = "is_zero")]
    pub previews: u32,
    /// It takes `release` (tfs-303): 1; 0 for one that keeps every construction it loaded.
    #[serde(skip_serializing_if = "is_zero")]
    pub releases: u32,
    /// Truthful, code-derived multi-GPU parallel capabilities supported by this runtime binary.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub parallel_capabilities: Vec<ParallelCapability>,
    /// Option B per-GPU pure-executor worker capability (`cl-1443`, Owner decision D2 2026-12-18):
    /// `1` when this worker supports per-gang on-first-use NCCL bootstrap (`MintNcclUniqueId`,
    /// `InitNcclComm`, `AbortNcclComm`) and cooperative step-boundary yielding (`Command::Yield`).
    #[serde(skip_serializing_if = "is_zero")]
    pub option_b_worker: u32,
    /// Canonical NVML physical GPU UUID bound to this per-GPU worker process (`cl-1444`).
    #[serde(skip_serializing_if = "String::is_empty")]
    pub gpu_uuid: String,
    /// Monotonic worker incarnation assigned by `NodeScheduler` at spawn (`cl-1444`).
    #[serde(skip_serializing_if = "is_zero")]
    pub worker_incarnation: u64,
    /// Dynamically loaded NCCL version integer (e.g. `23203` for 2.32.3; `0` if unavailable).
    #[serde(skip_serializing_if = "is_zero")]
    pub nccl_version: i32,
    /// Cooperative step-boundary yield capability (`cr-497`): `1` when this worker handles
    /// `Command::Yield` and exits cleanly with `terminal == "paused"` + `PausedCheckpoint`.
    #[serde(skip_serializing_if = "is_zero")]
    pub step_yield: u32,
    /// Cooperative multi-request shared-LLM hosting capability: `1` when this worker multiplexes
    /// concurrent `Invoke` commands for the same resident LLM construction over one shared
    /// `WorkerLlmHost` without a request-wide lock (`cr-445`).
    #[serde(skip_serializing_if = "is_zero")]
    pub concurrent_llm: u32,
    /// Runtime-verified Strassen CUDA kernel sidecar ABI schema hash (`0x{:016x}`) read from
    /// the actually loaded/probed sidecar library (`None` when no GPU sidecar is verified).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sidecar_schema_hash: Option<String>,
    /// Lowercase 64-hex SHA-256 digest computed from the actual on-disk/loaded Strassen kernel
    /// sidecar library (`libstrassen_kernels_sm*.{so,dll}` or `strassen_kernels_apple.metallib`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sidecar_sha256: Option<String>,
    /// Active TensorFS store lease IDs currently held by this read-only worker (`tfs-315`),
    /// echoed so Engine's single-writer store can reconcile live worker leases across restarts.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub active_leases: Vec<String>,
}

/// One preview of a call's latents (`author.preview`): the step it shows, and its picture.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct PreviewFrame {
    /// The step it shows, of `total` (0 of 0: before the first).
    pub position: u64,
    pub total: u64,
    pub media_type: String,
    pub width: u32,
    pub height: u32,
    /// 1 for a picture; a video's, its frames.
    pub frames: u32,
    #[serde(with = "base64_bytes")]
    pub data: Vec<u8>,
}

/// Words a call's text output made since its last (`Context._text`): appended to what came before.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct TextFrame {
    /// The result's field, and the item of it: 0 for a single output, from 1 a list's.
    pub output: String,
    pub index: u32,
    pub delta: String,
    /// Structured part index within this item (`0` for primary text part).
    #[serde(skip_serializing_if = "is_zero")]
    pub part_index: u32,
    /// Structured part kind (`"text"`, `"thinking"`; empty defaults to `"text"`).
    #[serde(skip_serializing_if = "String::is_empty")]
    pub part_kind: String,
    /// Monotonic committed delta sequence number within this item.
    #[serde(skip_serializing_if = "is_zero")]
    pub sequence: u64,
    /// Starting UTF-8 byte offset of `delta` within the item's committed part text.
    #[serde(skip_serializing_if = "is_zero")]
    pub byte_offset: u64,
    /// The call says no more: every word of its outputs is told, and what's left is to keep them.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub ended: bool,
}

/// The result document the invoke produced (`RESULT_DOCUMENT` or inline `< 4 MiB` JSON):
/// its digest, length, and optional inline UTF-8 canonical JSON payload (`cl-1495`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ResultRef {
    pub digest: String,
    pub length: u64,
    /// Inline canonical JSON payload when `length < INLINE_RESULT_MAX_BYTES` (`cl-1495`),
    /// eliminating `result.canonical` disk reads/writes on the fast path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inline_json: Option<String>,
}

impl ResultRef {
    /// Construct a `ResultRef` from canonical UTF-8 JSON bytes and their `sha256:<hex>` digest,
    /// inlining the JSON payload directly when `< INLINE_RESULT_MAX_BYTES` (`cl-1495`).
    pub fn from_canonical_bytes(digest: String, bytes: &[u8]) -> Self {
        let inline_json = if bytes.len() < INLINE_RESULT_MAX_BYTES {
            std::str::from_utf8(bytes).ok().map(str::to_owned)
        } else {
            None
        };
        Self {
            digest,
            length: bytes.len() as u64,
            inline_json,
        }
    }
}

/// Where rank 0 paused when `Outcome.terminal == "paused"` (`cr-497`). The state to go on from immediately follows the frame via
/// `platform::shm::send_slab_fd`: it's only ever in memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct PausedCheckpoint {
    pub next_step: u32,
    pub total_steps: u32,
}

/// An invocation's typed outcome: its terminal, origin, code and message.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Outcome {
    pub terminal: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub origin: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub code: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub message: String,
    /// The raising traceback of a failed invocation (diagnostics, never a terminal field).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub traceback: String,
    /// Compact step-boundary checkpoint emitted when `terminal == "paused"` (`cr-497`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paused_checkpoint: Option<PausedCheckpoint>,
}

/// One file of the invoke's result, by field path (`output_id`): its spool handle (or inline
/// bytes / `BlobStore` digest for zero-spool fast paths, `cl-1495`), kind, and size.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct Output {
    pub output_id: String,
    pub asset_ref: String,
    pub kind: String,
    #[serde(default)]
    pub media_type: String,
    #[serde(default)]
    pub size_bytes: Option<u64>,
    /// Optional inline base64 bytes for small `< 4 MiB` output artifacts (`cl-1495`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inline_bytes_b64: Option<String>,
    /// Optional engine `BlobStore` digest (`sha256:<hex>`) when backed by zero-copy shared memory.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub blob_id: String,
}

/// An invoke reply's `metrics`: its timings, memory peaks and end RSS.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct Metrics {
    pub handler_ms: Option<f64>,
    pub device_lease_ms: Option<f64>,
    pub d2h_wait_ms: Option<f64>,
    pub peak_vram_bytes: Option<i64>,
    pub peak_reserved_bytes: Option<i64>,
    pub activation_peak_bytes: Option<i64>,
    pub activation_peaks: BTreeMap<String, i64>,
    pub allocated_at_start_bytes: Option<i64>,
    pub working_peak_vram_bytes: Option<i64>,
    pub rss_at_end_bytes: Option<i64>,
    pub started_unix: Option<f64>,
    pub gpu_count: Option<u32>,
    pub shape_cell: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub planned_kernel_counts: BTreeMap<String, usize>,
}

/// A load reply's `facts`: its timings and the device and host memory after it.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct LoadFacts {
    pub cuda_init_ms: Option<f64>,
    pub prepare_ms: Option<f64>,
    pub stages: Vec<(String, f64)>,
    pub warm_ms: Option<f64>,
    pub filled_bytes: Option<u64>,
    pub device_free_bytes: Option<i64>,
    pub device_total_bytes: Option<i64>,
    pub allocator_bytes: Option<i64>,
    pub reserved_bytes: Option<i64>,
    pub rss_bytes: Option<i64>,
    /// The attention kernel each component's sites were given, and what was skipped and why.
    pub attention: Option<Value>,
}

/// The Runtime's residency report on an invoke reply: its notes and, per model, its graph
/// regions' counters (captures, replays, pool bytes, eager gaps). Relayed whole: fields this
/// side does not know are kept.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Residency {
    pub notes: serde_json::Map<String, Value>,
    pub graphs: BTreeMap<String, serde_json::Map<String, Value>>,
    #[serde(flatten)]
    pub other: serde_json::Map<String, Value>,
}

/// One part of a composite product: a spool file and the media time it adds.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PublishPart {
    pub local: String,
    pub duration_us: u64,
}

/// One decode per frame of whatever the executor sends (a reply, progress or a request); only
/// consumed business fields are represented, and every one is optional.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Frame {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub event: Option<Event>,
    /// A request or progress frame whose fields did not decode: why. A request is refused alone
    /// under its own sequence number and a progress frame is dropped; the executor goes on.
    #[serde(skip)]
    pub malformed: String,
    /// A `request` frame's request, decoded from the same members (`Request::decode`).
    #[serde(skip)]
    pub request: Option<Request>,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub reply: String,
    #[serde(skip_serializing_if = "is_false")]
    pub ok: bool,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub code: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub detail: String,
    /// A refusal's own terminal (`refused`/`failed`) and origin (`request`/`author`/`runtime`).
    #[serde(skip_serializing_if = "String::is_empty")]
    pub terminal: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub origin: String,
    /// A traced command refusal's raising traceback.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub traceback: String,
    #[serde(flatten)]
    pub hello: Hello,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub outcome: Option<Outcome>,
    #[serde(skip_serializing_if = "is_false")]
    pub quiescent: bool,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub poisoned: String,
    #[serde(skip_serializing_if = "is_false")]
    pub reused: bool,
    /// Map: this explicit program was prepared now. None is weight-only warming.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prepared: Option<bool>,
    /// `start` on a CUDA device: why its Runtime serves it none of its native kernels (the pure wheel, or kernels that don't
    /// load); empty: it does (cl-913).
    #[serde(skip_serializing_if = "String::is_empty")]
    pub kernels_absent: String,
    /// An `invoke` refused for want of GPU memory: the bytes its GPU must have free, with what the worker can give back, for it to start.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub needs_free_bytes: Option<u64>,
    /// An `invoke` that lacked memory: which, and how much.
    #[serde(deserialize_with = "lenient", skip_serializing_if = "Option::is_none")]
    pub short: Option<Shortage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result_ref: Option<ResultRef>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub outputs: Vec<Output>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_output_bytes: Option<u64>,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub request_id: String,
    #[serde(skip_serializing_if = "is_zero")]
    pub seq: u64,
    #[serde(skip_serializing_if = "is_unknown_kind")]
    pub kind: Kind,
    #[serde(skip_serializing_if = "is_false")]
    pub descriptor: bool,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub name: String,
    /// `load` and `invoke` telemetry: one of a shape this side does not read is absent, never the
    /// reply's failure.
    #[serde(deserialize_with = "lenient", skip_serializing_if = "Option::is_none")]
    pub facts: Option<LoadFacts>,
    #[serde(deserialize_with = "lenient", skip_serializing_if = "Option::is_none")]
    pub metrics: Option<Metrics>,
    /// `invoke`: the Runtime's residency report, relayed into the run's measurements; one of
    /// another shape reads as absent.
    #[serde(deserialize_with = "lenient", skip_serializing_if = "Option::is_none")]
    pub residency: Option<Residency>,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub stage: String,
    /// Typed execution phase for `Event::Progress` (`cl-1443`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase: Option<StagePhase>,
    /// Sub-step heartbeat for slow streaming blocks/tiles (`cl-1443`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub substep: Option<SubstepProgress>,
    /// `Event::NcclUniqueIdMinted` / `NcclCommReady` / `NcclInitFailed` / `NcclCommAborted`: communicator identity.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub comm_id: u64,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub comm_generation: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gang_gpus: Vec<PhysicalGpuId>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub nccl_unique_id_b64: String,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub nccl_comm_bytes: u64,
    /// `attach_shared_weight_slab` / `detach_shared_weight_slab` reply slab identifier (`tfs-316`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub slab_id: String,
    /// `Event::ResidencyReport`: authoritative per-GPU residency & VRAM/host-RAM snapshot.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gpu_residency: Vec<GpuResidency>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub position: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total: Option<u64>,
    /// What `position` counts: empty for steps, which alone time the run and are where it can pause; `tokens` for a decode's, whose
    /// `total` is only its cap; anything else (`slices`) is its stage's share.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub unit: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stage_fraction: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub step_ms: Option<f64>,
    #[serde(skip_serializing_if = "is_zero")]
    pub advance: u64,
    /// `progress`: the child call whose stage a job relays.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub call_request: Option<String>,
    /// A `preview` progress frame's picture.
    #[serde(deserialize_with = "lenient", skip_serializing_if = "Option::is_none")]
    pub preview: Option<PreviewFrame>,
    /// A `text` progress frame's words.
    #[serde(deserialize_with = "lenient", skip_serializing_if = "Option::is_none")]
    pub text: Option<TextFrame>,
    /// A retained observation (`kind` log): `name` is its message, `value` its level and `fields`
    /// its scalars.
    #[serde(skip_serializing_if = "Value::is_null")]
    pub value: Value,
    #[serde(skip_serializing_if = "Value::is_null")]
    pub fields: Value,
    /// PrepareRequest: the request's normalized features (its shape).
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub features: BTreeMap<String, Value>,
    /// `start`: the executor's legs, `[[name, ms], ...]`; read leniently.
    #[serde(skip_serializing_if = "Value::is_null")]
    pub stages: Value,
    /// `invoke`: its ranks' execution records and its observation tail; read leniently, kept as the run's measurements.
    #[serde(skip_serializing_if = "Value::is_null")]
    pub execution: Value,
    #[serde(skip_serializing_if = "Value::is_null")]
    pub observations: Value,
    /// `invoke`: some attention site of the call applied the request's pin.
    #[serde(skip_serializing_if = "is_false")]
    pub attention_applied: bool,
    /// `invoke`: the rows of how the request was served other than as sent; read row by row.
    #[serde(skip_serializing_if = "Value::is_null")]
    pub adjustments: Value,
    /// `load`/`map`/`invoke`: authoritative post-command residency snapshot across this
    /// executor's GPUs. Present on `load`/`map`/`invoke` replies; `None` on other frame kinds.
    #[serde(deserialize_with = "lenient", skip_serializing_if = "Option::is_none")]
    pub resident_models: Option<Vec<ResidentModel>>,
    /// `vram_cap_applied`: committed per-GPU software VRAM cap in bytes (`0` = uncapped).
    #[serde(skip_serializing_if = "is_zero")]
    pub vram_cap_bytes: u64,
    /// `vram_cap_applied`: observed live GPU VRAM usage in bytes after applying the cap.
    #[serde(skip_serializing_if = "is_zero")]
    pub actual_vram_bytes: u64,
    /// `vram_cap_applied`: monotonic `SetVramCap.cap_seq` echoed back for fencing.
    #[serde(skip_serializing_if = "is_zero")]
    pub cap_seq: u64,
}

/// One request field an executor served other than as sent: a row of [`Frame::adjustments`], which
/// the engine keeps with the run.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct Adjustment {
    /// The request field's path: `steps`, `assets.2.asset`.
    pub field: String,
    pub kind: AdjustmentKind,
    pub requested: String,
    pub applied: String,
    pub reason: String,
    /// `handler`, or what the Runtime applied: `policy`, `checkpoint:…`, `adapter:…`.
    pub source: String,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AdjustmentKind {
    Adjusted,
    Clamp,
    Warn,
    /// An input the function has no use for, left out.
    Ignored,
}

impl AdjustmentKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Adjusted => "adjusted",
            Self::Clamp => "clamp",
            Self::Warn => "warn",
            Self::Ignored => "ignored",
        }
    }
}

impl From<Adjustment> for Value {
    fn from(row: Adjustment) -> Self {
        serde_json::json!(row)
    }
}

impl Frame {
    /// The rows of `adjustments`, each read by itself. The error of a malformed one names its field and kind, and never a value:
    /// somebody typed those.
    pub fn adjustment_rows(&self) -> impl Iterator<Item = Result<Adjustment, String>> {
        let rows: &[Value] = match &self.adjustments {
            Value::Null => &[],
            Value::Array(rows) => rows.as_slice(),
            other => std::slice::from_ref(other),
        };
        rows.iter().map(|row| {
            Adjustment::deserialize(row).map_err(|_| {
                let said = |key: &str| row[key].as_str().unwrap_or("?");
                let lacking: Vec<_> = ["field", "kind", "requested", "applied", "reason", "source"]
                    .into_iter().filter(|key| !row[*key].is_string()).collect();
                let why = if lacking.is_empty() { "unknown kind".into() } else { format!("no text in {}", lacking.join(", ")) };
                format!("field {}, kind {}: {why}", said("field"), said("kind"))
            })
        })
    }

    /// A `log` observation (`Telemetry.log`) as its log line: the level (debug, info, warning or
    /// error) and the message followed by ` key=value` for each field.
    pub fn log(&self) -> Option<(&'static str, String)> {
        if self.kind != Kind::Log {
            return None;
        }
        let level = match self.value.as_str().map(str::to_ascii_lowercase).as_deref() {
            Some("warning" | "warn") => "warning",
            Some("error" | "critical" | "fatal") => "error",
            Some("debug") => "debug",
            _ => "info",
        };
        let mut text = self.name.clone();
        for (key, value) in self.fields.as_object().into_iter().flatten() {
            match value {
                Value::String(s) if !s.is_empty() && !s.contains(char::is_whitespace) => {
                    text.push_str(&format!(" {key}={s}"))
                }
                other => text.push_str(&format!(" {key}={other}")),
            }
        }
        Some((level, text))
    }
}

// --------------------------------------------------------------------------- the executor's requests

/// One request an executor makes of Engine during a call, tagged by `kind`, sent as
/// `{"event": "request", "seq": N, **request}` and answered under its `seq`.
///
/// Child calls (`ChildCall`) use single-hop multiplexed completion push directly on the existing
/// worker socket under the original `seq` (eliminating `ChildEvents` and `ChildPoll`, `cl-1495`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Request {
    ChildCall(ChildCall),
    ChildCancel(ChildCancel),
    ChildForget(ChildForget),
    /// A parent releasing its GPU lane/grant while parked awaiting a child (`cr-444` Spec #5).
    GpuRelease(GpuRelease),
    /// A parent reacquiring its previously released GPU lane/grant after a child wait resumes.
    GpuReacquire(GpuReacquire),
    /// A hint about a future call: Engine may prepare its weights.
    ModelPrefetch(ModelPrefetch),
    /// A model this call reads now: Engine fetches what of it isn't here before every other download, and answers once
    /// it has, so the executor reads it from disk.
    ModelNeed(ModelNeed),
    /// Show one asset to the run's owner now, as a product of a declared output.
    Publish(Publish),
    /// A weights output's TensorFS reference, which the Runtime committed or uploaded.
    CheckpointItem(CheckpointItem),
    /// A memoized method's key, before its scope opens.
    StageMemoLookup(StageMemoLookup),
    /// The outcome of a looked-up miss.
    StageMemoStore(StageMemoStore),
}

/// A file the caller saved in this attempt and passes to its child: its spool handle, and the
/// digest `payload` names it by, which its bytes must have.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SavedFile {
    pub asset_ref: String,
    pub digest: String,
    pub media_type: String,
}

/// Start a child call: its callee, its request and the files passed to it, once per `call_index`.
/// Engine pushes progress (`state = "progress"`) and final completion (`state = "succeeded"`,
/// failed, or canceled) directly under this request's `seq` (`cl-1495`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChildCall {
    pub call_index: u64,
    pub module: String,
    pub export: String,
    /// Explicit marker for typed child calls carrying a nonempty matching `schema_hash`
    /// (`cl-1497`: enforced uniformly for both native Strassen and `.wasm` callers).
    #[serde(default, skip_serializing_if = "is_false")]
    pub typed: bool,
    /// 16-hex-char wire-schema compatibility hash checked at Engine admission before execution.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub schema_hash: String,
    /// The callee's canonical request document.
    pub payload: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub progress_label: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub saved: Vec<SavedFile>,
}

/// Cancel a child call, by index; its answer is `pending`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChildCancel {
    pub call_index: u64,
}

/// Drop a child call's record, by index, once it has ended.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChildForget {
    pub call_index: u64,
}

/// A parent giving up its GPU lane/grant while suspended awaiting a child; it has no fields.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GpuRelease {}

/// Reacquire a parent GPU grant previously released via [`GpuRelease`] (`cr-444` Spec #5).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GpuReacquire {
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub grant_token: String,
}

/// A future call's callee and its model choices, for Engine to prepare.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelPrefetch {
    pub module: String,
    pub export: String,
    /// The canonical `{slot: ModelChoice | None}` document.
    #[serde(default)]
    pub payload: String,
}

/// A checkpoint the call's own function reads now (an on-demand model it builds, or a
/// read-through fetch-on-miss from TensorFS) and the components it reads (all when both
/// `components` and `object` are empty; only `object` when `components` is empty and `object`
/// names a specific digest): what isn't here comes first, with the machine's whole downloader (cl-966).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelNeed {
    pub manifest: String,
    #[serde(default)]
    pub components: Vec<String>,
    /// Optional explicit object sha256 digest fallback when the missed object is not owned by a
    /// named component (or to ensure the missed object is always included alongside `components`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub object: String,
    /// Exact object digests (`sha256` hex) requested for this checkpoint (`tfs-313` / TV-3).
    /// Computed once by the caller via `wanted_filtered` against its header + commit tree;
    /// the engine validates every digest against the checkpoint's closure (header or commit
    /// `repo_files`), holds them, and downloads exactly them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub objects: Vec<String>,
}

/// One product to show now: the result file field it belongs to, its spool file or `parts`, its kind.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Publish {
    pub output: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub label: String,
    pub asset_ref: String,
    pub asset_kind: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub media_type: String,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub size_bytes: u64,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub digest: String,
    /// A composite product: its bytes are these parts concatenated in order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub parts: Vec<PublishPart>,
}

/// A weights output's commit: its repository, revision and the tag moved to it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CheckpointItem {
    pub output: String,
    pub model_id: String,
    /// The commit (its tree id).
    pub revision: String,
    /// The private tag the Runtime moved there.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub tag: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub variant: String,
}

/// A memoized method's key and the scope (`stage`, `numerics`) it is looked up in.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StageMemoLookup {
    pub key: String,
    pub stage: String,
    pub numerics: String,
}

/// `local` names the entry's spool file; empty means nothing is stored and `reason` says why.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StageMemoStore {
    pub key: String,
    pub stage: String,
    pub numerics: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub local: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub sha256: String,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub length: u64,
    #[serde(default, skip_serializing_if = "is_zero_ms")]
    pub cost_ms: f64,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub reason: String,
}

impl Request {
    /// One request from a request frame's members (`event` and `seq` beside them are ignored);
    /// the error names a needed member's path or an unknown `kind`.
    pub fn decode(fields: Value) -> Result<Request, String> {
        fn one<T: serde::de::DeserializeOwned>(fields: Value) -> Result<T, String> {
            serde_path_to_error::deserialize(fields).map_err(|e| misread_at(&e))
        }
        let kind = fields.get("kind").and_then(Value::as_str).unwrap_or_default().to_owned();
        Ok(match kind.as_str() {
            "child_call" => Request::ChildCall(one(fields)?),
            "child_cancel" => Request::ChildCancel(one(fields)?),
            "child_forget" => Request::ChildForget(one(fields)?),
            "gpu_release" => Request::GpuRelease(one(fields)?),
            "gpu_reacquire" => Request::GpuReacquire(one(fields)?),
            "model_prefetch" => Request::ModelPrefetch(one(fields)?),
            "model_need" => Request::ModelNeed(one(fields)?),
            "publish" => Request::Publish(one(fields)?),
            "checkpoint_item" => Request::CheckpointItem(one(fields)?),
            "stage_memo_lookup" => Request::StageMemoLookup(one(fields)?),
            "stage_memo_store" => Request::StageMemoStore(one(fields)?),
            other => return Err(format!("unknown request `{other}`")),
        })
    }
}

// --------------------------------------------------------------------------- Engine's answers

/// Engine's answer to one executor request, under its `seq`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Answer {
    pub event: String,
    pub seq: u64,
    pub ok: bool,
    pub code: String,
    pub detail: String,
    /// One fd follows the answer. Sent only when true.
    #[serde(skip_serializing_if = "is_false")]
    pub descriptor: bool,
    pub sha256: String,
    pub length: u64,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub digest: String,
    #[serde(skip_serializing_if = "is_zero")]
    pub sequence: u64,
    /// `CallState` (a managed call): its state, child, canonical result and byte grants.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub state: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub child_request_id: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub result: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub byte_grants: Vec<ByteGrant>,
    /// Advisory: a progress of a shape this side does not read is absent, never the answer's
    /// failure.
    #[serde(skip_serializing_if = "Option::is_none", deserialize_with = "lenient")]
    pub progress: Option<CallProgress>,
    /// A failed child call's raising traceback, whole (its triage's).
    #[serde(skip_serializing_if = "String::is_empty")]
    pub traceback: String,
    /// A memo hit: the entry's verified copy in the run's spool, and what producing it cost.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub local: String,
    #[serde(skip_serializing_if = "is_zero_ms")]
    pub cost_ms: f64,
    /// The memo scope computed one key twice, differently: the executor stops reusing it.
    #[serde(skip_serializing_if = "is_false")]
    pub disputed: bool,
    /// A memo store: whether the entry was kept, else why not.
    #[serde(skip_serializing_if = "is_false")]
    pub stored: bool,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub reason: String,
}

impl Default for Answer {
    fn default() -> Self {
        Self {
            event: "answer".into(),
            seq: 0,
            ok: false,
            code: String::new(),
            detail: String::new(),
            descriptor: false,
            sha256: String::new(),
            length: 0,
            digest: String::new(),
            sequence: 0,
            state: String::new(),
            child_request_id: String::new(),
            result: String::new(),
            byte_grants: Vec::new(),
            progress: None,
            traceback: String::new(),
            local: String::new(),
            cost_ms: 0.0,
            disputed: false,
            stored: false,
            reason: String::new(),
        }
    }
}

impl Answer {
    /// A refusal of a request this side does not serve (`capability_unavailable`).
    pub fn unavailable(seq: u64) -> Self {
        Self {
            seq,
            code: "capability_unavailable".into(),
            detail: "owner has not qualified this operation".into(),
            ..Self::default()
        }
    }
    /// A bare success under `seq`.
    pub fn ok(seq: u64) -> Self {
        Self { ok: true, code: String::new(), detail: String::new(), ..Self::unavailable(seq) }
    }
    /// A refusal under `seq` with its `code` and `detail`.
    pub fn refused(seq: u64, code: &str, detail: impl Into<String>) -> Self {
        Self { code: code.into(), detail: detail.into(), ..Self::unavailable(seq) }
    }
}

/// A child's result byte, granted zero-copy via Engine's `BlobStore` (`blob_id`) or inline
/// (`inline_bytes_b64` for `< 4 MiB`), with optional legacy `local` path (`cl-1495`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ByteGrant {
    pub output_id: String,
    pub kind: String,
    pub digest: String,
    pub local: PathBuf,
    pub length: u64,
    pub content_bytes: u64,
    #[serde(default)]
    pub media_type: String,
    /// Zero-copy `BlobStore` digest (`sha256:<hex>`) for `memfd`/shm-backed child media (`cl-1495`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub blob_id: String,
    /// Inline base64 bytes for small `< 4 MiB` child media (`cl-1495`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inline_bytes_b64: Option<String>,
    /// True when a read-only `SharedSlabRo` (`memfd`/shm) FD for this grant immediately follows
    /// the enclosing `Answer` frame on the IPC stream via `platform::shm::send_slab_fd` (`cl-1495`).
    #[serde(default, skip_serializing_if = "is_false")]
    pub slab_fd: bool,
}

/// A managed call's newest progress: its sequence and the child's progress frame.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CallProgress {
    pub sequence: u64,
    pub payload: Json,
}

// --------------------------------------------------------------------------- helpers

/// A field of the shape this side reads, else absent: never a reason to refuse the frame.
fn lenient<'de, D: serde::Deserializer<'de>, T: serde::de::DeserializeOwned>(d: D) -> Result<Option<T>, D::Error> {
    Ok(serde_json::from_value(Value::deserialize(d)?).ok())
}
fn is_zero<T: Default + PartialEq>(value: &T) -> bool {
    *value == T::default()
}
fn is_false(value: &bool) -> bool {
    !*value
}
fn is_unknown_kind(kind: &Kind) -> bool {
    *kind == Kind::Unknown
}
fn is_zero_ms(value: &f64) -> bool {
    *value == 0.0
}
/// The Runtime's own default retained-output capacity (`MAX_OUTPUT_BYTES`).
fn max_output_bytes() -> u64 {
    256 << 20
}

/// A JSON document carried as it is (a request's payload, an interface).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Json(pub Value);

/// Public TensorFS transport options. Engine forwards a supplied token without acquiring one: at
/// the run's Hub, the run capability its computer minted, never an account's sign-in.
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TensorFSOptions {
    pub endpoint: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub token: String,
    /// When `token` expires; 0: unknown.
    #[serde(skip_serializing_if = "is_zero")]
    pub expires_unix_ms: i64,
    /// An endpoint's private CA, base64 DER on the wire.
    #[serde(with = "base64_bytes", skip_serializing_if = "Vec::is_empty")]
    pub ca_der: Vec<u8>,
}

impl std::fmt::Debug for TensorFSOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TensorFSOptions")
            .field("endpoint", &self.endpoint)
            .field("token", &"<redacted>")
            .finish_non_exhaustive()
    }
}

/// `bytes` as a `T`, or the member that doesn't fit and what was expected there, without its value.
pub fn read_json<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> Result<T, String> {
    let mut json = serde_json::Deserializer::from_slice(bytes);
    let read = serde_path_to_error::deserialize(&mut json).map_err(|e| misread_at(&e))?;
    json.end().map_err(|e| misread(&e))?;
    Ok(read)
}

/// Why a JSON document couldn't be read, for a log, a kept record or an answer: what was expected and where, without the value.
pub fn misread(error: &serde_json::Error) -> String {
    let said = error.to_string();
    if !error.is_data() || said.starts_with("missing field `") {
        return said;
    }
    let quotes = ["invalid type: ", "invalid value: ", "invalid length ", "unknown variant `", "unknown field `"];
    match said.rsplit_once(", expected ").filter(|_| quotes.iter().any(|quote| said.starts_with(quote))) {
        Some((_, expected)) => format!("a value doesn't fit: expected {expected}"),
        None if error.line() > 0 => format!("a value doesn't fit, at line {} column {}", error.line(), error.column()),
        None => "a value doesn't fit".into(),
    }
}

/// [`misread`], after the path of the member it is about.
pub fn misread_at(error: &serde_path_to_error::Error<serde_json::Error>) -> String {
    match error.path().iter().next() {
        Some(_) => format!("{}: {}", error.path(), misread(error.inner())),
        None => misread(error.inner()),
    }
}

/// Bytes as base64 text.
pub mod base64_bytes {
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    use serde::{Deserialize, Deserializer, Serializer, de::Error as _};

    /// The bytes as standard base64 text.
    pub fn serialize<S: Serializer>(bytes: &[u8], serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&STANDARD.encode(bytes))
    }

    /// Bytes from standard base64 text; text that is not base64 is an error.
    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<u8>, D::Error> {
        STANDARD
            .decode(String::deserialize(deserializer)?)
            .map_err(D::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A document whose value doesn't fit is told where and what was expected, in every way serde words it: never the value.
    #[test]
    fn an_unread_document_is_told_without_its_values() {
        #[derive(Debug, Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Shot {
            #[allow(dead_code)]
            seconds: u8,
            #[serde(default)]
            #[allow(dead_code)]
            look: Option<Look>,
        }
        #[derive(Debug, Deserialize)]
        #[serde(rename_all = "snake_case")]
        enum Look {
            Wide,
        }
        let told = |text: &str| misread(&serde_json::from_str::<Shot>(text).unwrap_err());
        assert_eq!(told(r#"{"seconds":"a secret, expected or not"}"#), "a value doesn't fit: expected u8 at line 1 column 38");
        assert_eq!(told(r#"{"look":"wide"}"#), "missing field `seconds` at line 1 column 15");
        assert_eq!(told(r#"{"seconds":1"#), "EOF while parsing an object at line 1 column 12");
        for text in [r#"{"seconds":31337}"#, r#"{"seconds":1,"look":"secret"}"#, r#"{"seconds":1,"secret":2}"#, r#"["secret"]"#, r#""secret""#] {
            let told = told(text);
            assert!(told.starts_with("a value doesn't fit") && !told.contains("secret") && !told.contains("31337"), "{told}");
        }
        let call = serde_json::json!({"cmd": "invoke", "request_id": ["secret"]});
        let told = Command::decode(&serde_json::to_vec(&call).unwrap()).unwrap_err();
        assert!(told.starts_with("request_id: a value doesn't fit") && !told.contains("secret"), "{told}");
    }
    use std::io::Cursor;

    #[test]
    fn a_malformed_adjustment_is_named_without_its_values() {
        let row = |change: Value| {
            let mut row = serde_json::json!({"field": "prompt", "kind": "ignored", "requested": "a secret", "applied": "", "reason": "", "source": "policy"});
            row.as_object_mut().unwrap().extend(change.as_object().unwrap().clone());
            row
        };
        let rows = serde_json::json!([row(serde_json::json!({})), row(serde_json::json!({"kind": "else"})), row(serde_json::json!({"applied": ["a secret"]})), "a secret"]);
        let said: Vec<_> = Frame { adjustments: rows, ..Frame::default() }.adjustment_rows().map(|row| row.map(|row| row.requested)).collect();
        assert_eq!(said, [
            Ok("a secret".into()),
            Err("field prompt, kind else: unknown kind".into()),
            Err("field prompt, kind ignored: no text in applied".into()),
            Err("field ?, kind ?: no text in field, kind, requested, applied, reason, source".into()),
        ]);
    }

    #[test]
    fn frame_and_reply_types_round_trip_through_wire_helpers() {
        let mut sealed = BTreeMap::new();
        sealed.insert("CUDA_VISIBLE_DEVICES".into(), "0".into());
        sealed.insert("TENSORFS_HOME".into(), "/var/tensorfs".into());
        let hello_frame = Frame {
            reply: "hello".into(),
            ok: true,
            hello: Hello {
                transport_challenge: "nonce-123".into(),
                pid: 42,
                ppid: 1,
                pgid: 42,
                runtime_version: "0.50.0".into(),
                tensorfs_version: "0.28.0".into(),
                sealed: sealed.clone(),
                previews: 1,
                releases: 1,
                parallel_capabilities: Vec::new(),
                option_b_worker: 1,
                gpu_uuid: "GPU-test-0".into(),
                worker_incarnation: 1,
                nccl_version: 23203,
                step_yield: 1,
                concurrent_llm: 1,
                sidecar_schema_hash: Some("0x0123456789abcdef".into()),
                sidecar_sha256: Some("c".repeat(64)),
                active_leases: vec!["lease-1".into()],
            },
            ..Frame::default()
        };
        let progress_frame = Frame {
            event: Some(Event::Progress),
            request_id: "req-1".into(),
            kind: Kind::Preview,
            preview: Some(PreviewFrame {
                position: 3,
                total: 10,
                media_type: "image/jpeg".into(),
                width: 64,
                height: 64,
                frames: 1,
                data: vec![0xff, 0xd8, 0xff],
            }),
            text: Some(TextFrame {
                output: "caption".into(),
                index: 0,
                delta: "hello".into(),
                ..TextFrame::default()
            }),
            ..Frame::default()
        };
        let invoke_reply = Frame {
            reply: "invoke".into(),
            ok: true,
            outcome: Some(Outcome {
                terminal: "completed".into(),
                origin: String::new(),
                code: String::new(),
                message: String::new(),
                traceback: String::new(),
                paused_checkpoint: None,
            }),
            result_ref: Some(ResultRef {
                digest: "sha256:abcd".into(),
                length: 128,
                inline_json: Some(r#"{"ok":true}"#.into()),
            }),
            quiescent: true,
            ..Frame::default()
        };

        let mut wire = Vec::new();
        write_frame(&mut wire, &hello_frame).unwrap();
        write_frame(&mut wire, &progress_frame).unwrap();
        write_frame(&mut wire, &invoke_reply).unwrap();

        let mut cursor = Cursor::new(wire);
        let raw_hello = read_frame(&mut cursor).unwrap().unwrap();
        let decoded_hello: Frame = serde_json::from_slice(&raw_hello).unwrap();
        assert_eq!(decoded_hello.reply, "hello");
        assert!(decoded_hello.ok);
        assert_eq!(decoded_hello.hello, hello_frame.hello);

        let raw_progress = read_frame(&mut cursor).unwrap().unwrap();
        let decoded_progress: Frame = serde_json::from_slice(&raw_progress).unwrap();
        assert_eq!(decoded_progress.event, Some(Event::Progress));
        assert_eq!(decoded_progress.kind, Kind::Preview);
        assert_eq!(decoded_progress.preview, progress_frame.preview);
        assert_eq!(decoded_progress.text, progress_frame.text);
        // Non-hello frames must not bloat JSON with empty hello defaults.
        let progress_json: Value = serde_json::from_slice(&raw_progress).unwrap();
        assert!(progress_json.get("transport_challenge").is_none());

        let raw_invoke = read_frame(&mut cursor).unwrap().unwrap();
        let decoded_invoke: Frame = serde_json::from_slice(&raw_invoke).unwrap();
        assert_eq!(decoded_invoke.reply, "invoke");
        assert!(decoded_invoke.ok);
        assert_eq!(decoded_invoke.outcome, invoke_reply.outcome);
        assert_eq!(decoded_invoke.result_ref, invoke_reply.result_ref);
        assert!(decoded_invoke.quiescent);

        // Clean EOF after the last frame returns None.
        assert_eq!(read_frame(&mut cursor).unwrap(), None);
    }

    #[test]
    fn frame_io_guards_lengths_and_eof() {
        assert_eq!(read_frame(Cursor::new(Vec::<u8>::new())).unwrap(), None);
        // Truncated header
        assert_eq!(
            read_frame(Cursor::new(vec![0u8, 0])).unwrap_err().kind(),
            std::io::ErrorKind::UnexpectedEof
        );
        // Zero length
        assert_eq!(
            read_frame(Cursor::new(0u32.to_be_bytes().to_vec())).unwrap_err().kind(),
            std::io::ErrorKind::InvalidData
        );
        // Over MAX_FRAME
        let over = (MAX_FRAME as u32 + 1).to_be_bytes().to_vec();
        assert_eq!(
            read_frame(Cursor::new(over)).unwrap_err().kind(),
            std::io::ErrorKind::InvalidData
        );
        // Truncated body
        let mut truncated = 10u32.to_be_bytes().to_vec();
        truncated.extend_from_slice(b"abc");
        assert_eq!(
            read_frame(Cursor::new(truncated)).unwrap_err().kind(),
            std::io::ErrorKind::UnexpectedEof
        );
        // Empty write rejected
        assert_eq!(
            write_frame_bytes(Vec::new(), &[]).unwrap_err().kind(),
            std::io::ErrorKind::InvalidInput
        );
        assert!(SEALED_ENV_NAMES.contains(&"CUDA_VISIBLE_DEVICES"));
        assert!(SEALED_ENV_NAMES.contains(&"NCCL_GRAPH_REGISTER"));
        assert!(SEALED_ENV_NAMES.contains(&"NCCL_LOCAL_REGISTER"));
        assert!(SEALED_ENV_NAMES.contains(&"NCCL_RUNTIME_CONNECT"));
        assert!(SEALED_ENV_NAMES.contains(&"NCCL_NVLS_ENABLE"));
        assert!(!SEALED_ENV_NAMES.contains(&"TENSORFS_HOME"));
        assert!(!SEALED_ENV_NAMES.contains(&"COZY_HOME"));
    }

    #[test]
    fn model_need_decodes_with_and_without_explicit_object() {
        let legacy = serde_json::json!({
            "event": "request",
            "seq": 7,
            "kind": "model_need",
            "manifest": "sha256:abcd",
            "components": ["transformer_ref"],
        });
        assert_eq!(
            Request::decode(legacy).unwrap(),
            Request::ModelNeed(ModelNeed {
                manifest: "sha256:abcd".into(),
                components: vec!["transformer_ref".into()],
                object: String::new(),
                objects: Vec::new(),
            })
        );

        let with_obj = serde_json::json!({
            "event": "request",
            "seq": 8,
            "kind": "model_need",
            "manifest": "abcd",
            "components": [],
            "object": "deadbeef",
        });
        assert_eq!(
            Request::decode(with_obj).unwrap(),
            Request::ModelNeed(ModelNeed {
                manifest: "abcd".into(),
                components: vec![],
                object: "deadbeef".into(),
                objects: Vec::new(),
            })
        );

        let with_objects = serde_json::json!({
            "event": "request",
            "seq": 9,
            "kind": "model_need",
            "manifest": "sha256:abcd",
            "components": [],
            "objects": ["1111", "2222"],
        });
        let decoded = Request::decode(with_objects).unwrap();
        assert_eq!(
            decoded,
            Request::ModelNeed(ModelNeed {
                manifest: "sha256:abcd".into(),
                components: Vec::new(),
                object: String::new(),
                objects: vec!["1111".into(), "2222".into()],
            })
        );
        // Empty selective fields must be omitted on the wire for backward compatibility.
        let minimal_json = serde_json::to_value(Request::ModelNeed(ModelNeed {
            manifest: "sha256:abcd".into(),
            components: vec!["transformer".into()],
            object: String::new(),
            objects: Vec::new(),
        }))
        .unwrap();
        assert!(minimal_json.get("objects").is_none());
    }

    #[test]
    fn option_b_nccl_yield_commands_and_legacy_removals_roundtrip() {
        // Legacy multi-lane / preemption / elastic-reconfig commands are retired and decode as unknown.
        for legacy_cmd in [
            "open_lane",
            "external_gpus",
            "resume",
            "suspend_gang",
            "yield_lender_vram",
            "restore_lender",
            "resume_gang",
            "stage_expand_rank",
            "cancel_expand_stage",
            "reconfig_gang",
        ] {
            let wire = format!(r#"{{"cmd":"{legacy_cmd}"}}"#);
            assert!(
                Command::decode(wire.as_bytes()).is_err(),
                "retired command `{legacy_cmd}` must be refused"
            );
        }

        // `Command::Yield` (`cr-497`) round-trips cleanly with and without `attempt_id`.
        let y = Command::Yield(Yield {
            request_id: "req-pause-1".into(),
            attempt_id: Some(AttemptId(2)),
        });
        assert_eq!(y.name(), "yield");
        assert!(Command::NAMES.contains(&"yield"));
        let y_wire = serde_json::to_vec(&y).unwrap();
        assert!(matches!(
            Command::decode(&y_wire).unwrap(),
            Command::Yield(Yield {
                ref request_id,
                attempt_id: Some(AttemptId(2)),
            }) if request_id == "req-pause-1"
        ));
        let y_unscoped = Command::Yield(Yield {
            request_id: "req-pause-legacy".into(),
            attempt_id: None,
        });
        let y_unscoped_str = serde_json::to_string(&y_unscoped).unwrap();
        assert!(!y_unscoped_str.contains("attempt_id"));
        assert!(matches!(
            Command::decode(y_unscoped_str.as_bytes()).unwrap(),
            Command::Yield(Yield {
                ref request_id,
                attempt_id: None,
            }) if request_id == "req-pause-legacy"
        ));

        // `Command::SetVramCap`, `Event::VramCapApplied`, and `Start.external_vram_cap_bytes`
        // round-trip cleanly and omit optional fields when unset.
        let svc = Command::SetVramCap(SetVramCap {
            gpu_memory_limit: 47 << 30,
            cap_seq: 9,
        });
        assert_eq!(svc.name(), "set_vram_cap");
        assert!(Command::NAMES.contains(&"set_vram_cap"));
        let svc_wire = serde_json::to_vec(&svc).unwrap();
        assert!(matches!(
            Command::decode(&svc_wire).unwrap(),
            Command::SetVramCap(SetVramCap {
                gpu_memory_limit,
                cap_seq: 9,
            }) if gpu_memory_limit == (47 << 30)
        ));
        let applied = Frame {
            event: Some(Event::VramCapApplied),
            ok: true,
            vram_cap_bytes: 47 << 30,
            actual_vram_bytes: 42 << 30,
            cap_seq: 9,
            ..Frame::default()
        };
        let applied_rt: Frame =
            serde_json::from_slice(&serde_json::to_vec(&applied).unwrap()).unwrap();
        assert_eq!(applied_rt.event, Some(Event::VramCapApplied));
        assert_eq!(applied_rt.vram_cap_bytes, 47 << 30);
        assert_eq!(applied_rt.actual_vram_bytes, 42 << 30);
        assert_eq!(applied_rt.cap_seq, 9);

        let start_ext = Command::Start(Start {
            devices: "0".into(),
            application: "app".into(),
            external_vram_cap_bytes: Some(24 << 30),
            ..Start::default()
        });
        let start_ext_wire = serde_json::to_vec(&start_ext).unwrap();
        assert!(matches!(
            Command::decode(&start_ext_wire).unwrap(),
            Command::Start(s) if s.external_vram_cap_bytes == Some(24 << 30)
        ));
        let start_no_ext = Command::Start(Start::default());
        assert!(
            !serde_json::to_string(&start_no_ext)
                .unwrap()
                .contains("external_vram_cap_bytes")
        );

        // `Invoke.resume_checkpoint` defaults to false (omitted on wire) and round-trips.
        let inv_no_ckpt = Command::decode(
            br#"{"cmd":"invoke","request_id":"r-fresh","construction":"c","entrypoint":"e","spool":"/tmp/s"}"#,
        )
        .unwrap();
        match &inv_no_ckpt {
            Command::Invoke(inv) => {
                assert!(!inv.resume_checkpoint);
                assert!(!serde_json::to_string(&inv_no_ckpt).unwrap().contains("resume_checkpoint"));
            }
            other => panic!("expected Invoke, got {other:?}"),
        }
        let inv_with_ckpt = Command::decode(
            br#"{"cmd":"invoke","request_id":"r-res","construction":"c","entrypoint":"e","spool":"/tmp/s","resume_checkpoint":true}"#,
        )
        .unwrap();
        match &inv_with_ckpt {
            Command::Invoke(inv) => {
                assert!(inv.resume_checkpoint);
                let reencoded = serde_json::to_vec(&inv_with_ckpt).unwrap();
                assert!(matches!(
                    Command::decode(&reencoded).unwrap(),
                    Command::Invoke(d) if d.resume_checkpoint
                ));
            }
            other => panic!("expected Invoke, got {other:?}"),
        }

        // `Outcome` paused checkpoint round-trips inside `Frame` via wire helpers and omits when `None`.
        let paused_frame = Frame {
            reply: "invoke".into(),
            ok: true,
            request_id: "req-pause-1".into(),
            quiescent: true,
            outcome: Some(Outcome {
                terminal: "paused".into(),
                paused_checkpoint: Some(PausedCheckpoint { next_step: 3, total_steps: 20 }),
                ..Outcome::default()
            }),
            ..Frame::default()
        };
        let mut wire_buf = Vec::new();
        write_frame(&mut wire_buf, &paused_frame).unwrap();
        let raw_paused = read_frame(Cursor::new(wire_buf)).unwrap().unwrap();
        let dec_paused: Frame = serde_json::from_slice(&raw_paused).unwrap();
        assert_eq!(dec_paused.outcome, paused_frame.outcome);
        let follower_paused = Outcome {
            terminal: "paused".into(),
            ..Outcome::default()
        };
        assert!(!serde_json::to_string(&follower_paused).unwrap().contains("paused_checkpoint"));

        let gang = vec![PhysicalGpuId::new("GPU-1"), PhysicalGpuId::new("GPU-2")];
        let mint = Command::MintNcclUniqueId(MintNcclUniqueId { comm_id: 91, gang_gpus: gang.clone(), comm_generation: 7, worker_incarnation: 3 });
        assert_eq!(mint.name(), "mint_nccl_unique_id");
        assert!(Command::NAMES.contains(&"mint_nccl_unique_id"));
        assert!(matches!(Command::decode(&serde_json::to_vec(&mint).unwrap()).unwrap(), Command::MintNcclUniqueId(m) if m.comm_id == 91 && m.effective_comm_id() == 91 && m.comm_generation == 7 && m.worker_incarnation == 3 && m.gang_gpus == gang));

        let init = Command::InitNcclComm(InitNcclComm { comm_id: 91, gang_gpus: gang.clone(), comm_generation: 7, rank: 1, world_size: 2, ordered_physical_ranks: vec![1, 2], unique_id_b64: "AAAA".into(), worker_incarnation: 4 });
        assert_eq!(init.name(), "init_nccl_comm");
        assert!(matches!(Command::decode(&serde_json::to_vec(&init).unwrap()).unwrap(), Command::InitNcclComm(i) if i.comm_id == 91 && i.rank == 1 && i.world_size == 2 && i.ordered_physical_ranks == vec![1, 2] && i.unique_id_b64 == "AAAA"));

        let abort = Command::AbortNcclComm(AbortNcclComm { comm_id: 91, gang_gpus: gang.clone(), comm_generation: 7, worker_incarnation: 4, reason: "peer_eof".into() });
        assert_eq!(abort.name(), "abort_nccl_comm");
        assert!(matches!(Command::decode(&serde_json::to_vec(&abort).unwrap()).unwrap(), Command::AbortNcclComm(a) if a.comm_id == 91 && a.comm_generation == 7 && a.reason == "peer_eof"));

        let attach = Command::AttachSharedWeightSlab(AttachSharedWeightSlab { slab_id: "slab-0".into(), digest: "sha256:deadbeef".into(), byte_len: 4 << 20, worker_incarnation: 4 });
        assert_eq!(attach.name(), "attach_shared_weight_slab");
        assert!(Command::NAMES.contains(&"attach_shared_weight_slab"));
        assert!(matches!(Command::decode(&serde_json::to_vec(&attach).unwrap()).unwrap(), Command::AttachSharedWeightSlab(s) if s.slab_id == "slab-0" && s.digest == "sha256:deadbeef" && s.byte_len == (4 << 20)));
        let detach = Command::DetachSharedWeightSlab(DetachSharedWeightSlab { slab_id: "slab-0".into(), worker_incarnation: 4 });
        assert_eq!(detach.name(), "detach_shared_weight_slab");
        assert!(Command::NAMES.contains(&"detach_shared_weight_slab"));
        assert!(matches!(Command::decode(&serde_json::to_vec(&detach).unwrap()).unwrap(), Command::DetachSharedWeightSlab(s) if s.slab_id == "slab-0" && s.worker_incarnation == 4));

        // Invoke carries Option B fields + resume_checkpoint cleanly with defaults for backward compatibility.
        let gang_invoke = Command::decode(
            br#"{"cmd":"invoke","request_id":"r2","construction":"c2","entrypoint":"run","spool":"/tmp/s","attempt_id":2,"scope_id":3,"worker_incarnation":5,"gpus":[1,2],"group_generation":7,"vram_budget":25769803776,"host_ram_credit_bytes":34359738368,"resume_checkpoint":true}"#,
        )
        .expect("decode gang invoke");
        match gang_invoke {
            Command::Invoke(inv) => {
                assert_eq!(inv.attempt_id, Some(AttemptId(2)));
                assert_eq!(inv.scope_id, Some(ScopeId(3)));
                assert_eq!(inv.worker_incarnation, 5);
                assert_eq!(inv.gpus, vec![1, 2]);
                assert_eq!(inv.group_generation, 7);
                assert_eq!(inv.vram_budget, Some(25769803776));
                assert_eq!(inv.host_ram_credit_bytes, Some(34359738368));
                assert!(inv.resume_checkpoint);
            }
            other => panic!("expected Invoke, got {other:?}"),
        }

        // Distinguish absent legacy Invoke credit (`None`) from explicit zero credit (`Some(0)`).
        let legacy_invoke = Command::decode(
            br#"{"cmd":"invoke","request_id":"r-leg","construction":"c2","entrypoint":"run","spool":"/tmp/s"}"#,
        )
        .expect("decode legacy invoke");
        match legacy_invoke {
            Command::Invoke(ref inv) => {
                assert_eq!(inv.host_ram_credit_bytes, None);
                let encoded = serde_json::to_string(&legacy_invoke).unwrap();
                assert!(!encoded.contains("host_ram_credit_bytes"));
            }
            other => panic!("expected Invoke, got {other:?}"),
        }
        let zero_invoke = Command::decode(
            br#"{"cmd":"invoke","request_id":"r-zero","construction":"c2","entrypoint":"run","spool":"/tmp/s","host_ram_credit_bytes":0}"#,
        )
        .expect("decode zero-credit invoke");
        match zero_invoke {
            Command::Invoke(ref inv) => {
                assert_eq!(inv.host_ram_credit_bytes, Some(0));
                let encoded = serde_json::to_string(&zero_invoke).unwrap();
                assert!(encoded.contains(r#""host_ram_credit_bytes":0"#));
                assert!(matches!(
                    Command::decode(encoded.as_bytes()).unwrap(),
                    Command::Invoke(decoded) if decoded.host_ram_credit_bytes == Some(0)
                ));
            }
            other => panic!("expected Invoke, got {other:?}"),
        }

        // Typed StagePhase round-trips and aliases legacy `"decode"`/`"peak_vram"` to `PeakDecode`.
        let phase_frame: Frame = serde_json::from_slice(
            br#"{"event":"progress","request_id":"r2","phase":"peak_decode"}"#,
        )
        .unwrap();
        assert_eq!(phase_frame.phase, Some(StagePhase::PeakDecode));
        assert!(phase_frame.phase.unwrap().is_peak());
        let legacy_phase: Frame = serde_json::from_slice(
            br#"{"event":"progress","request_id":"r2","phase":"decode"}"#,
        )
        .unwrap();
        assert_eq!(legacy_phase.phase, Some(StagePhase::PeakDecode));

        // Option B residency report & gang preemption event frames round-trip cleanly.
        let res_frame = Frame {
            event: Some(Event::ResidencyReport),
            gpu_residency: vec![
                GpuResidency {
                    gpu: PhysicalGpuId::new("GPU-1"),
                    local_ordinal: 1,
                    worker_incarnation: 5,
                    nvml_free_bytes: 20 << 30,
                    varena_reclaimable_bytes: 8 << 30,
                    varena_pinned_bytes: 4 << 30,
                    nccl_comm_bytes: 55 << 20,
                    host_ram_used_bytes: 12 << 30,
                    saved_chats_bytes: 3 << 30,
                    resident_models: vec![],
                    quiescent: true,
                    varena_poisoned: false,
                },
                GpuResidency {
                    gpu: PhysicalGpuId::new("GPU-2"),
                    local_ordinal: 2,
                    worker_incarnation: 6,
                    nvml_free_bytes: 1 << 30,
                    varena_reclaimable_bytes: 0,
                    varena_pinned_bytes: 0,
                    nccl_comm_bytes: 0,
                    host_ram_used_bytes: 0,
                    saved_chats_bytes: 0,
                    resident_models: vec![],
                    quiescent: false,
                    varena_poisoned: true,
                },
            ],
            ..Frame::default()
        };
        let dec_res: Frame = serde_json::from_slice(&serde_json::to_vec(&res_frame).unwrap()).unwrap();
        assert_eq!(dec_res.event, Some(Event::ResidencyReport));
        assert_eq!(dec_res.gpu_residency, res_frame.gpu_residency);
        assert!(dec_res.gpu_residency[0].quiescent && !dec_res.gpu_residency[0].varena_poisoned);
        assert!(!dec_res.gpu_residency[1].quiescent && dec_res.gpu_residency[1].varena_poisoned);

        // Legacy ResidencyReport JSON without `quiescent` or `varena_poisoned` defaults both to false.
        let legacy_res: Frame = serde_json::from_slice(
            br#"{"event":"residency_report","gpu_residency":[{"gpu":"GPU-0","local_ordinal":0,"worker_incarnation":1,"nvml_free_bytes":1024,"varena_reclaimable_bytes":0,"varena_pinned_bytes":0}]}"#,
        )
        .unwrap();
        assert!(!legacy_res.gpu_residency[0].quiescent);
        assert!(!legacy_res.gpu_residency[0].varena_poisoned);
    }

    #[test]
    fn frame_resident_models_roundtrip_empty_and_legacy_compat() {
        // Legacy reply without `resident_models` decodes as `None` and omits field on wire.
        let legacy: Frame =
            serde_json::from_slice(br#"{"reply":"invoke","ok":true,"quiescent":true}"#)
                .expect("decode legacy invoke");
        assert!(legacy.resident_models.is_none());
        let legacy_json = serde_json::to_value(&legacy).expect("serialize legacy");
        assert!(legacy_json.get("resident_models").is_none());

        // Explicit empty snapshot decodes as `Some(vec![])` (distinct from legacy `None`).
        let empty: Frame = serde_json::from_slice(
            br#"{"reply":"map","ok":true,"resident_models":[]}"#,
        )
        .expect("decode empty snapshot");
        assert_eq!(empty.resident_models, Some(vec![]));

        // Full multi-GPU snapshot round-trips every tier and flag.
        let entries = vec![
            ResidentModel {
                construction: "gpu-h3".into(),
                gpu: 0,
                tier: ResidencyTier::Gpu,
                holds_ram: true,
                ..Default::default()
            },
            ResidentModel {
                construction: "gpu-qwen".into(),
                gpu: 1,
                tier: ResidencyTier::Ram,
                needs_load: true,
                ..Default::default()
            },
            ResidentModel {
                construction: "gpu-flux".into(),
                gpu: 0,
                tier: ResidencyTier::Cold,
                ..Default::default()
            },
        ];
        let frame = Frame {
            reply: "invoke".into(),
            ok: true,
            quiescent: true,
            resident_models: Some(entries.clone()),
            ..Frame::default()
        };
        let wire = serde_json::to_vec(&frame).expect("encode frame");
        let decoded: Frame = serde_json::from_slice(&wire).expect("decode frame");
        assert_eq!(decoded.resident_models, Some(entries));

        // Malformed `resident_models` falls back leniently to `None` without failing decode.
        let malformed: Frame = serde_json::from_slice(
            br#"{"reply":"invoke","ok":true,"resident_models":"not-an-array"}"#,
        )
        .expect("decode malformed leniently");
        assert!(malformed.resident_models.is_none());
    }

    #[test]
    fn nccl_init_failed_event_frame_roundtrips() {
        let gang = vec![PhysicalGpuId::new("GPU-1"), PhysicalGpuId::new("GPU-2")];
        let frame = Frame {
            event: Some(Event::NcclInitFailed), comm_id: 17, comm_generation: 3,
            gang_gpus: gang.clone(), detail: "ncclCommInitRankConfig timeout".into(),
            hello: Hello { gpu_uuid: "GPU-2".into(), worker_incarnation: 9, ..Hello::default() },
            ..Frame::default()
        };
        let wire = serde_json::to_vec(&frame).expect("encode nccl_init_failed");
        let json: Value = serde_json::from_slice(&wire).expect("parse json");
        assert_eq!((&json["event"], &json["comm_id"], &json["comm_generation"], &json["gpu_uuid"], &json["worker_incarnation"]), (&Value::from("nccl_init_failed"), &Value::from(17), &Value::from(3), &Value::from("GPU-2"), &Value::from(9)));
        let dec: Frame = serde_json::from_slice(&wire).expect("decode nccl_init_failed");
        assert_eq!((dec.event, dec.comm_id, dec.comm_generation, dec.gang_gpus, dec.detail.as_str(), dec.hello.gpu_uuid.as_str(), dec.hello.worker_incarnation), (Some(Event::NcclInitFailed), 17, 3, gang, "ncclCommInitRankConfig timeout", "GPU-2", 9));
    }
}

