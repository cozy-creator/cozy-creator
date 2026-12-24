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
mod staged_inputs;
pub use staged_inputs::{
    INPUT_NOT_STAGED_CODE, StagedInputError, StagedInputs, parse_sha256_digest,
};

/// The result document's spool name.
pub const RESULT_DOCUMENT: &str = "result.canonical";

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

/// Machine-global monotonic job identifier assigned by `Engine::NodeScheduler` (`cl-1443`).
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

/// Authoritative fencing stamp carried on EVERY cross-process gang preemption command and
/// acknowledgement (`cl-1445`). Stale messages from older incarnations, communicator generations,
/// attempts, or pause epochs are rejected unconditionally.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(default)]
pub struct GangControlStamp {
    pub job_id: JobId,
    pub attempt_id: AttemptId,
    pub worker_incarnation: u64,
    pub group_generation: u64,
    pub pause_epoch: u64,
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
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub resident_models: Vec<ResidentModel>,
    /// `true` when emitted from a quiescent (between-invoke) executor point (`Load`, `Map`,
    /// `Release`, post-`Invoke`) where `varena_reclaimable_bytes` includes full idle model
    /// residency; `false` for live mid-invoke reports (`YieldLenderVram` / `RestoreLender`).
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
    /// Out-of-band background pre-pack & optional secondary-stream H2D pre-upload hint for the
    /// next queued construction while the active GPU model is denoising (#4301); consumed out of
    /// band, without a reply. Sent only to an executor whose hello says `prewarms`. An empty
    /// `construction` cancels any in-flight background prewarm.
    Prewarm(Box<Prewarm>),
    /// Evict all in-memory transient caches (Tier-0 stage memo, pre-encode cache, queued
    /// project-scoped preparations) associated with an encrypted/private project when that
    /// project locks or closes (`cl-1416` / RB-3).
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
    /// Step 1 of the 8-step cross-process gang preemption protocol (`cl-1445`): sent to EVERY rank
    /// in the gang naming `lending_gpu`. Every rank stops at the exact same completed `step_idx`
    /// and drains collectives before replying `Event::GangStepStopped` (or `Event::AckNotYieldable`).
    SuspendGang(SuspendGang),
    /// Step 3 of the 8-step protocol (`cl-1445`): sent ONLY to `lending_gpu` AFTER all ranks have
    /// confirmed the exact same `step_idx`, asking it to unmap VMM weights + trim non-registered
    /// scratch and reply `Event::AckYielded`. Non-lender ranks keep all weights hot in VRAM.
    YieldLenderVram(YieldLenderVram),
    /// Step 6 of the 8-step protocol (`cl-1445`): sent ONLY to `lending_gpu` after the interactive
    /// borrower drains, asking it to restore mappings + verify registration validity and reply
    /// `Event::LenderRestored`.
    RestoreLender(RestoreLender),
    /// Step 7 of the 8-step protocol (`cl-1445`): sent to EVERY rank in the gang ONLY after
    /// `Event::LenderRestored { ok: true }` commits the round, resuming denoising at `step_idx + 1`.
    ResumeGang(ResumeGang),
    /// Attach an Engine-owned read-only shared host weight slab (`tfs-316`, `cl-1443`).
    /// The OS slab handle/fd immediately follows this frame via `platform::shm::send_slab_fd`.
    AttachSharedWeightSlab(AttachSharedWeightSlab),
    /// Detach a previously attached read-only shared host weight slab (`tfs-316`, `cl-1443`).
    DetachSharedWeightSlab(DetachSharedWeightSlab),
    /// Pre-stage weights and warm communicator on a joining GPU before elastic expand (`cr-468`).
    StageExpandRank(StageExpandRank),
    /// Abort an in-flight elastic expand pre-staging request on a joining GPU (`cr-468`).
    CancelExpandStage(CancelExpandStage),
    /// Reconfigure gang membership at a fenced step boundary (expand or contract, `cr-468`).
    ReconfigGang(ReconfigGang),
}

impl Command {
    /// Every `cmd` Engine sends.
    pub const NAMES: [&'static str; 24] = [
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
        "prewarm",
        "forget_project",
        "mint_nccl_unique_id",
        "init_nccl_comm",
        "abort_nccl_comm",
        "suspend_gang",
        "yield_lender_vram",
        "restore_lender",
        "resume_gang",
        "attach_shared_weight_slab",
        "detach_shared_weight_slab",
        "stage_expand_rank",
        "cancel_expand_stage",
        "reconfig_gang",
    ];

    /// One command from its wire bytes. An unknown member is ignored and a missing one takes its
    /// default; the error names a needed member's path (`spool`, `bits`) or an unknown `cmd`.
    pub fn decode(data: &[u8]) -> Result<Command, String> {
        fn one<T: serde::de::DeserializeOwned>(fields: Value) -> Result<T, String> {
            serde_path_to_error::deserialize(fields).map_err(|e| e.to_string())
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
            "prewarm" => Command::Prewarm(Box::new(one(fields)?)),
            "forget_project" => Command::ForgetProject(one(fields)?),
            "mint_nccl_unique_id" => Command::MintNcclUniqueId(one(fields)?),
            "init_nccl_comm" => Command::InitNcclComm(one(fields)?),
            "abort_nccl_comm" => Command::AbortNcclComm(one(fields)?),
            "suspend_gang" => Command::SuspendGang(one(fields)?),
            "yield_lender_vram" => Command::YieldLenderVram(one(fields)?),
            "restore_lender" => Command::RestoreLender(one(fields)?),
            "resume_gang" => Command::ResumeGang(one(fields)?),
            "attach_shared_weight_slab" => Command::AttachSharedWeightSlab(one(fields)?),
            "detach_shared_weight_slab" => Command::DetachSharedWeightSlab(one(fields)?),
            "stage_expand_rank" => Command::StageExpandRank(one(fields)?),
            "cancel_expand_stage" => Command::CancelExpandStage(one(fields)?),
            "reconfig_gang" => Command::ReconfigGang(one(fields)?),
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
            Self::Prewarm(_) => "prewarm",
            Self::ForgetProject(_) => "forget_project",
            Self::MintNcclUniqueId(_) => "mint_nccl_unique_id",
            Self::InitNcclComm(_) => "init_nccl_comm",
            Self::AbortNcclComm(_) => "abort_nccl_comm",
            Self::SuspendGang(_) => "suspend_gang",
            Self::YieldLenderVram(_) => "yield_lender_vram",
            Self::RestoreLender(_) => "restore_lender",
            Self::ResumeGang(_) => "resume_gang",
            Self::AttachSharedWeightSlab(_) => "attach_shared_weight_slab",
            Self::DetachSharedWeightSlab(_) => "detach_shared_weight_slab",
            Self::StageExpandRank(_) => "stage_expand_rank",
            Self::CancelExpandStage(_) => "cancel_expand_stage",
            Self::ReconfigGang(_) => "reconfig_gang",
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
    /// The machine's mode: idle memory yields to foreign programs too. Peers donate either way.
    #[serde(default)]
    pub shared: bool,
    /// Each GPU's limit while it drives this computer's display, in the session's device order:
    /// its total less what the display keeps free at the driver (0: it drives none; empty: none
    /// does). The development `gpu_memory_limit` holds where it is lower.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub display_limit: Vec<u64>,
    /// A GPU of the session drives this computer's display (a shared machine): its calls pause
    /// for the desktop to draw.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_pace: Option<DisplayPace>,
    /// A dev machine (`dev = true` in its config.toml): the Runtime audits its CUDA graphs'
    /// replays against their calls as written.
    #[serde(default, skip_serializing_if = "is_false")]
    pub dev: bool,
    /// Optional path to a sandboxed WebAssembly Component Model package (`module.wasm`) hosted by
    /// `cozy-runtime` via `wasmtime`. When set, invocations execute inside the Wasm sandbox.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wasm_module: Option<PathBuf>,
    /// Expected lowercase 64-hex SHA-256 digest of `wasm_module`. When set, `cozy-runtime`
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
            shared: false,
            display_limit: Vec::new(),
            display_pace: None,
            dev: false,
            wasm_module: None,
            wasm_sha256: None,
        }
    }
}

/// How a call shares a GPU with the display it drives (`machine.display_pace`): it pauses
/// `pause_ms` (a 60 Hz frame) after each `work_ms` of work, keeping about work / (work + pause)
/// of its speed. A `pause_ms` of 0 never pauses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct DisplayPace {
    pub work_ms: u32,
    pub pause_ms: u32,
}
impl Default for DisplayPace {
    fn default() -> Self {
        Self { work_ms: 80, pause_ms: 16 }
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

/// Out-of-band background pre-pack & optional secondary-stream H2D pre-upload hint for the next
/// queued model while the active GPU model finishes denoising (`#4301`).
///
/// Sending an empty `construction` (or empty `models`) cancels any in-flight background prewarm.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Prewarm {
    #[serde(default)]
    pub construction: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub models: Vec<Binding>,
    /// `Level::Ram` = background host-RAM pre-pack only; `Level::Gpu` = host-RAM pre-pack plus
    /// opportunistic secondary-stream async H2D pre-upload when free VRAM exceeds `vram_margin_bytes`.
    #[serde(default)]
    pub level: Level,
    /// Minimum free VRAM headroom (bytes) that MUST remain free for the active GPU model before
    /// any secondary-stream H2D pre-upload is attempted.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub vram_margin_bytes: u64,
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

/// Step 1 of the 8-step cross-process gang preemption protocol (`cl-1445`): stop every rank at
/// the exact same completed `step_idx` and drain collectives.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SuspendGang {
    pub stamp: GangControlStamp,
    pub request_id: String,
    pub lending_gpu: PhysicalGpuId,
    pub is_lender: bool,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub reason: String,
}

/// Step 3 of the 8-step cross-process gang preemption protocol (`cl-1445`): sent ONLY to
/// `lending_gpu` after all ranks confirm the exact same `step_idx`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct YieldLenderVram {
    pub stamp: GangControlStamp,
    pub request_id: String,
    pub lending_gpu: PhysicalGpuId,
    pub step_idx: u64,
}

/// Step 6 of the 8-step cross-process gang preemption protocol (`cl-1445`): sent ONLY to
/// `lending_gpu` after the interactive borrower drains.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct RestoreLender {
    pub stamp: GangControlStamp,
    pub request_id: String,
    pub lending_gpu: PhysicalGpuId,
    /// Optional scheduler-issued host-RAM credit (`None` = absent/legacy no-override,
    /// `Some(0)` = explicit zero-byte ceiling).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_ram_credit_bytes: Option<u64>,
}

/// Step 7 of the 8-step cross-process gang preemption protocol (`cl-1445`): sent to EVERY rank in
/// the gang after `lending_gpu` confirms restoration, resuming at `step_idx + 1`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ResumeGang {
    pub stamp: GangControlStamp,
    pub request_id: String,
    pub step_idx: u64,
}

/// Pre-stage weights and verify communicator readiness on a joining GPU while rank 0 continues
/// denoising (`cr-468`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct StageExpandRank {
    pub stamp: GangControlStamp, pub request_id: String, pub target_gpus: Vec<PhysicalGpuId>,
    #[serde(skip_serializing_if = "Option::is_none")] pub target_comm_id: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")] pub target_comm_gen: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")] pub vram_budget_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")] pub host_ram_credit_bytes: Option<u64>,
}

/// Abort an in-flight elastic expand pre-staging request on a joining GPU (`cr-468`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct CancelExpandStage {
    pub stamp: GangControlStamp, pub request_id: String,
    #[serde(skip_serializing_if = "String::is_empty")] pub reason: String,
}

/// Apply an elastic gang membership reconfiguration (expand or contract) at a fenced step
/// boundary (`cr-468`). When `detach == true`, the worker drops out immediately.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ReconfigGang {
    pub stamp: GangControlStamp, pub request_id: String, pub target_gpus: Vec<PhysicalGpuId>,
    pub new_rank: u32, pub new_world_size: u32,
    #[serde(skip_serializing_if = "Option::is_none")] pub target_comm_id: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")] pub target_comm_gen: Option<u64>,
    #[serde(skip_serializing_if = "is_false")] pub detach: bool,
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
    /// Machine-global job ID assigned by `Engine::NodeScheduler` (`cl-1443`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job_id: Option<JobId>,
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
    /// Strict live `StepVerifier` qualification mode (`--verify-plan`): fail the invocation on any
    /// plan drift or verifier build error instead of logging in `ObserveOnly` mode.
    #[serde(default, skip_serializing_if = "is_false")]
    pub verify_plan: bool,
    /// Optional host checkpoint file produced by a prior paused invocation (`cr-497`).
    /// When `Some(path)`, rank 0 skips front-end encoding and resumes from `next_step`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resume_checkpoint: Option<PathBuf>,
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
}

/// One model's construction: where its weights are and how to fill them. A weightless binding
/// names only its release.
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
    pub release: String,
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

/// One callable an attempt may call: its own package's, or another App's of its environment.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CallInterface {
    pub module: String,
    pub export: String,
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

/// One verified input file in the attempt's own spool.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InputFile {
    pub local: PathBuf,
    pub media_type: String,
    pub digest: String,
    pub length: u64,
    #[serde(default)]
    pub order: u64,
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
    /// Step 2 of 8-step gang preemption (`cl-1445`): rank stopped at `step_idx` with drained collectives.
    GangStepStopped,
    /// Step 3 of 8-step gang preemption (`cl-1445`): lending GPU unmapped VMM weights & trimmed scratch.
    AckYielded,
    /// Immediate refusal when a victim is in a non-yieldable phase (`PeakDecode` / final step, `cl-1443`).
    AckNotYieldable,
    /// Step 6 of 8-step gang preemption (`cl-1445`): lending GPU completed or failed VMM restoration.
    LenderRestored,
    /// Step 7 of 8-step gang preemption (`cl-1445`): rank resumed denoising after committed round.
    GangResumed,
    /// Elastic gang expand (`cr-468`): joining GPU finished (or failed) pre-staging weights/comm.
    ExpandRankStaged,
    /// Elastic gang reconfig (`cr-468`): active rank stopped at `step_idx` with drained collectives.
    GangReconfigStopped,
    /// Elastic gang reconfig (`cr-468`): surviving or joining rank resumed at `new_world_size`.
    GangReconfigResumed,
    /// Elastic gang reconfig (`cr-468`): cooperative refusal when a rank cannot reconfigure now.
    GangReconfigRejected,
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

/// Compiled-in, truthful multi-GPU capability reported by `cozy-runtime` in [`Hello`].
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
    /// It takes out-of-band `prewarm` hints (#4301): 1; 0 otherwise.
    #[serde(skip_serializing_if = "is_zero")]
    pub prewarms: u32,
    /// Truthful, code-derived multi-GPU parallel capabilities supported by this runtime binary.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub parallel_capabilities: Vec<ParallelCapability>,
    /// Option B per-GPU pure-executor worker capability (`cl-1443`, Owner decision D2 2026-12-18):
    /// `1` when this worker supports per-gang on-first-use NCCL bootstrap (`MintNcclUniqueId`,
    /// `InitNcclComm`, `AbortNcclComm`) and the 8-step gang preemption handshake.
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
    /// Tier 2 cooperative step-boundary VMM yield capability: `1` when this worker handles
    /// `SuspendGang` / `YieldLenderVram` / `RestoreLender` / `ResumeGang`.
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
}

/// The result document the invoke wrote to its spool (`RESULT_DOCUMENT`): its digest and length.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResultRef {
    pub digest: String,
    pub length: u64,
}

/// Compact step-boundary checkpoint emitted when `Outcome.terminal == "paused"` (`cr-497`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PausedCheckpoint {
    pub path: PathBuf,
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

/// One file of the invoke's result, by field path (`output_id`): its spool handle, kind and size.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Output {
    pub output_id: String,
    pub asset_ref: String,
    pub kind: String,
    #[serde(default)]
    pub media_type: String,
    #[serde(default)]
    pub size_bytes: Option<u64>,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan_verification_mismatches: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan_verification_checked_steps: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan_verification_mode: Option<String>,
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
    /// `invoke`: varena's record of the request (`Stats`), kept whole; another frame's `memory`
    /// of another shape reads as absent.
    #[serde(deserialize_with = "lenient", skip_serializing_if = "Option::is_none")]
    pub memory: Option<serde_json::Map<String, Value>>,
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
    /// Fencing stamp carried on cross-process gang preemption acks (`cl-1445`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stamp: Option<GangControlStamp>,
    /// Physical GPU UUID of the lending rank in a gang preemption ack (`cl-1445`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lending_gpu: Option<PhysicalGpuId>,
    /// `Event::AckYielded`: VMM bytes unmapped at the step boundary (`cl-1445`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub freed_vram_bytes: Option<u64>,
    /// `Event::AckYielded`: fresh post-reclaim free VRAM measured AFTER unmap (`cl-1445`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub post_reclaim_free_bytes: Option<u64>,
    /// `Event::GangStepStopped` / `Event::AckYielded` / `Event::GangResumed`: 0-based step index.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_idx: Option<u64>,
    /// `Event::GangStepStopped`: true once all outstanding NCCL collectives on this rank drained.
    #[serde(default, skip_serializing_if = "is_false")]
    pub collectives_drained: bool,
    /// `Event::AckNotYieldable`: estimated milliseconds until the non-yieldable phase completes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eta_ms: Option<u64>,
    /// `Event::AckNotYieldable`: typed/human reason why this rank cannot yield right now.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub not_yieldable_reason: String,
    /// `Event::LenderRestored`: whether restoration succeeded and NCCL registrations remain valid.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub restore_ok: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub registration_valid: Option<bool>,
    /// `Event::ExpandRankStaged`: whether the joining rank is warm and ready to attach (`cr-468`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expand_ready: Option<bool>,
    /// `Event::GangReconfigResumed`: committed post-reconfiguration world size (`cr-468`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub new_world_size: Option<u32>,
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
    /// What `position` counts: empty for steps, `tokens` for a decode's, whose `total` is only its cap.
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
    /// `invoke`: the executor's stage and step tracks, its ranks' execution records and its
    /// observation tail; read leniently, kept as the run's measurements.
    #[serde(skip_serializing_if = "Value::is_null")]
    pub attribution: Value,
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
}

impl Frame {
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
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Request {
    /// The socket Engine nudges when one of this attempt's calls moves (an fd follows the answer).
    ChildEvents(ChildEvents),
    ChildCall(ChildCall),
    ChildPoll(ChildPoll),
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

/// Ask for the child-call nudge socket; it has no fields.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ChildEvents {}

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
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChildCall {
    pub call_index: u64,
    pub module: String,
    pub export: String,
    /// Explicitly distinguishes generated typed Strassen calls (`true`, requiring a nonempty
    /// matching `schema_hash`) from legacy untyped clients (`false`, allowed only for legacy/Wasm
    /// callers).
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

/// Ask a child call's state (its answer's `CallState`), by index.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChildPoll {
    pub call_index: u64,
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
            serde_path_to_error::deserialize(fields).map_err(|e| e.to_string())
        }
        let kind = fields.get("kind").and_then(Value::as_str).unwrap_or_default().to_owned();
        Ok(match kind.as_str() {
            "child_events" => Request::ChildEvents(one(fields)?),
            "child_call" => Request::ChildCall(one(fields)?),
            "child_poll" => Request::ChildPoll(one(fields)?),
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

/// A child's result byte, granted into the caller's spool: what the caller checks against the
/// result's own record before it hands out a handle.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ByteGrant {
    pub output_id: String,
    pub kind: String,
    pub digest: String,
    pub local: PathBuf,
    pub length: u64,
    pub content_bytes: u64,
    #[serde(default)]
    pub media_type: String,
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
    use std::io::Cursor;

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
                prewarms: 1,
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
    fn prewarm_command_and_hello_capability_roundtrip() {
        let cmd = Command::Prewarm(Box::new(Prewarm {
            construction: "gpu-next-model".into(),
            models: vec![Binding {
                application: "krea-2".into(),
                snapshot: "sha256:aaaa".into(),
                store: "/tmp/store".into(),
                ..Binding::default()
            }],
            level: Level::Gpu,
            vram_margin_bytes: 2 * 1024 * 1024 * 1024,
        }));
        assert_eq!(cmd.name(), "prewarm");
        let wire = serde_json::to_vec(&cmd).expect("encode");
        let decoded = Command::decode(&wire).expect("decode");
        match decoded {
            Command::Prewarm(p) => {
                assert_eq!(p.construction, "gpu-next-model");
                assert_eq!(p.level, Level::Gpu);
                assert_eq!(p.vram_margin_bytes, 2 * 1024 * 1024 * 1024);
                assert_eq!(p.models.len(), 1);
                assert_eq!(p.models[0].application, "krea-2");
            }
            other => panic!("expected Prewarm, got {other:?}"),
        }
        // Empty cancel prewarm decodes cleanly.
        let cancel = Command::decode(br#"{"cmd":"prewarm"}"#).expect("decode cancel");
        assert!(matches!(cancel, Command::Prewarm(p) if p.construction.is_empty()));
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
    fn option_b_nccl_preemption_commands_and_legacy_removals_roundtrip() {
        // Legacy multi-lane / external_gpus / resume commands are retired and decode as unknown.
        for legacy_cmd in ["open_lane", "external_gpus", "resume"] {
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

        // `Invoke.resume_checkpoint` defaults to `None` (omitted on wire) and round-trips `Some(path)`.
        let inv_no_ckpt = Command::decode(
            br#"{"cmd":"invoke","request_id":"r-fresh","construction":"c","entrypoint":"e","spool":"/tmp/s"}"#,
        )
        .unwrap();
        match &inv_no_ckpt {
            Command::Invoke(inv) => {
                assert_eq!(inv.resume_checkpoint, None);
                assert!(!serde_json::to_string(&inv_no_ckpt).unwrap().contains("resume_checkpoint"));
            }
            other => panic!("expected Invoke, got {other:?}"),
        }
        let inv_with_ckpt = Command::decode(
            br#"{"cmd":"invoke","request_id":"r-res","construction":"c","entrypoint":"e","spool":"/tmp/s","resume_checkpoint":"/tmp/s/step_checkpoint.bin"}"#,
        )
        .unwrap();
        match &inv_with_ckpt {
            Command::Invoke(inv) => {
                assert_eq!(
                    inv.resume_checkpoint,
                    Some(PathBuf::from("/tmp/s/step_checkpoint.bin"))
                );
                let reencoded = serde_json::to_vec(&inv_with_ckpt).unwrap();
                assert!(matches!(
                    Command::decode(&reencoded).unwrap(),
                    Command::Invoke(d) if d.resume_checkpoint == Some(PathBuf::from("/tmp/s/step_checkpoint.bin"))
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
                paused_checkpoint: Some(PausedCheckpoint {
                    path: PathBuf::from("/tmp/spool/step_checkpoint.bin"),
                    next_step: 3,
                    total_steps: 20,
                }),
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

        let stamp = GangControlStamp {
            job_id: JobId(42),
            attempt_id: AttemptId(2),
            worker_incarnation: 5,
            group_generation: 7,
            pause_epoch: 11,
        };
        let suspend = Command::SuspendGang(SuspendGang {
            stamp,
            request_id: "r-42".into(),
            lending_gpu: PhysicalGpuId::new("GPU-1"),
            is_lender: true,
            reason: "interactive_preempt".into(),
        });
        assert_eq!(suspend.name(), "suspend_gang");
        assert!(matches!(
            Command::decode(&serde_json::to_vec(&suspend).unwrap()).unwrap(),
            Command::SuspendGang(s) if s.stamp == stamp && s.is_lender && s.lending_gpu == PhysicalGpuId::new("GPU-1")
        ));

        let yield_vram = Command::YieldLenderVram(YieldLenderVram {
            stamp,
            request_id: "r-42".into(),
            lending_gpu: PhysicalGpuId::new("GPU-1"),
            step_idx: 12,
        });
        assert_eq!(yield_vram.name(), "yield_lender_vram");
        assert!(matches!(
            Command::decode(&serde_json::to_vec(&yield_vram).unwrap()).unwrap(),
            Command::YieldLenderVram(y) if y.stamp == stamp && y.step_idx == 12
        ));

        let restore = Command::RestoreLender(RestoreLender {
            stamp,
            request_id: "r-42".into(),
            lending_gpu: PhysicalGpuId::new("GPU-1"),
            host_ram_credit_bytes: Some(16 << 30),
        });
        assert_eq!(restore.name(), "restore_lender");
        assert!(matches!(
            Command::decode(&serde_json::to_vec(&restore).unwrap()).unwrap(),
            Command::RestoreLender(r) if r.stamp == stamp && r.host_ram_credit_bytes == Some(16 << 30)
        ));

        // Explicit zero credit serializes as `"host_ram_credit_bytes":0` and decodes as `Some(0)`,
        // distinct from an omitted/legacy field (`None`).
        let restore_zero = Command::RestoreLender(RestoreLender {
            stamp,
            request_id: "r-42-zero".into(),
            lending_gpu: PhysicalGpuId::new("GPU-1"),
            host_ram_credit_bytes: Some(0),
        });
        let restore_zero_json = serde_json::to_string(&restore_zero).unwrap();
        assert!(restore_zero_json.contains(r#""host_ram_credit_bytes":0"#));
        assert!(matches!(
            Command::decode(restore_zero_json.as_bytes()).unwrap(),
            Command::RestoreLender(r) if r.host_ram_credit_bytes == Some(0)
        ));
        let restore_absent = Command::RestoreLender(RestoreLender {
            stamp,
            request_id: "r-42-absent".into(),
            lending_gpu: PhysicalGpuId::new("GPU-1"),
            host_ram_credit_bytes: None,
        });
        let restore_absent_json = serde_json::to_string(&restore_absent).unwrap();
        assert!(!restore_absent_json.contains("host_ram_credit_bytes"));
        assert!(matches!(
            Command::decode(restore_absent_json.as_bytes()).unwrap(),
            Command::RestoreLender(r) if r.host_ram_credit_bytes.is_none()
        ));

        let resume = Command::ResumeGang(ResumeGang {
            stamp,
            request_id: "r-42".into(),
            step_idx: 12,
        });
        assert_eq!(resume.name(), "resume_gang");
        assert!(matches!(
            Command::decode(&serde_json::to_vec(&resume).unwrap()).unwrap(),
            Command::ResumeGang(r) if r.stamp == stamp && r.step_idx == 12
        ));

        let stage = Command::StageExpandRank(StageExpandRank { stamp, request_id: "r-42".into(), target_gpus: gang.clone(), target_comm_id: Some(91), target_comm_gen: Some(7), vram_budget_bytes: Some(16 << 30), host_ram_credit_bytes: Some(8 << 30) });
        assert_eq!(stage.name(), "stage_expand_rank");
        assert!(Command::NAMES.contains(&"stage_expand_rank"));
        assert!(matches!(Command::decode(&serde_json::to_vec(&stage).unwrap()).unwrap(), Command::StageExpandRank(s) if s.stamp == stamp && s.target_gpus == gang && s.target_comm_id == Some(91)));
        let cancel_stage = Command::CancelExpandStage(CancelExpandStage { stamp, request_id: "r-42".into(), reason: "job_canceled".into() });
        assert!(cancel_stage.name() == "cancel_expand_stage" && Command::NAMES.contains(&"cancel_expand_stage"));
        assert!(matches!(Command::decode(&serde_json::to_vec(&cancel_stage).unwrap()).unwrap(), Command::CancelExpandStage(c) if c.stamp == stamp && c.reason == "job_canceled"));
        let reconfig = Command::ReconfigGang(ReconfigGang { stamp, request_id: "r-42".into(), target_gpus: gang.clone(), new_rank: 1, new_world_size: 2, target_comm_id: Some(91), target_comm_gen: Some(7), detach: false });
        assert!(reconfig.name() == "reconfig_gang" && Command::NAMES.contains(&"reconfig_gang"));
        assert!(matches!(Command::decode(&serde_json::to_vec(&reconfig).unwrap()).unwrap(), Command::ReconfigGang(r) if r.stamp == stamp && r.new_rank == 1 && r.new_world_size == 2 && !r.detach));
        for (ev, ready, ws) in [(Event::ExpandRankStaged, Some(true), None), (Event::GangReconfigStopped, None, None), (Event::GangReconfigResumed, None, Some(2)), (Event::GangReconfigRejected, None, None)] {
            let f = Frame { event: Some(ev), stamp: Some(stamp), expand_ready: ready, new_world_size: ws, step_idx: Some(5), collectives_drained: true, ..Frame::default() };
            let dec: Frame = serde_json::from_slice(&serde_json::to_vec(&f).unwrap()).unwrap();
            assert_eq!((dec.event, dec.stamp, dec.expand_ready, dec.new_world_size), (Some(ev), Some(stamp), ready, ws));
        }

        // Invoke carries Option B fields cleanly with defaults for backward compatibility.
        let gang_invoke = Command::decode(
            br#"{"cmd":"invoke","request_id":"r2","construction":"c2","entrypoint":"run","spool":"/tmp/s","job_id":9,"attempt_id":2,"scope_id":3,"worker_incarnation":5,"gpus":[1,2],"group_generation":7,"vram_budget":25769803776,"host_ram_credit_bytes":34359738368}"#,
        )
        .expect("decode gang invoke");
        match gang_invoke {
            Command::Invoke(inv) => {
                assert_eq!(inv.job_id, Some(JobId(9)));
                assert_eq!(inv.attempt_id, Some(AttemptId(2)));
                assert_eq!(inv.scope_id, Some(ScopeId(3)));
                assert_eq!(inv.worker_incarnation, 5);
                assert_eq!(inv.gpus, vec![1, 2]);
                assert_eq!(inv.group_generation, 7);
                assert_eq!(inv.vram_budget, Some(25769803776));
                assert_eq!(inv.host_ram_credit_bytes, Some(34359738368));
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

        // Full multi-GPU snapshot round-trips every tier and `needs_load`.
        let entries = vec![
            ResidentModel {
                construction: "gpu-h3".into(),
                gpu: 0,
                tier: ResidencyTier::Gpu,
                needs_load: false,
            },
            ResidentModel {
                construction: "gpu-qwen".into(),
                gpu: 1,
                tier: ResidencyTier::Ram,
                needs_load: true,
            },
            ResidentModel {
                construction: "gpu-flux".into(),
                gpu: 0,
                tier: ResidencyTier::Cold,
                needs_load: false,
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

    #[test]
    fn metrics_plan_verification_fields_roundtrip() {
        let m = Metrics {
            plan_verification_mismatches: Some(1),
            plan_verification_checked_steps: Some(3),
            plan_verification_mode: Some("observe_only".into()),
            ..Metrics::default()
        };
        let wire = serde_json::to_vec(&m).expect("encode metrics");
        let dec: Metrics = serde_json::from_slice(&wire).expect("decode metrics");
        assert_eq!(dec.plan_verification_mismatches, Some(1));
        assert_eq!(dec.plan_verification_checked_steps, Some(3));
        assert_eq!(dec.plan_verification_mode.as_deref(), Some("observe_only"));
    }
}

