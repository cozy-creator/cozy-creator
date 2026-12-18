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
/// `--tensorfs-store`, `--local-origins`, `--sidecar`, `--metallib`, `--llm-bin`) pass on argv.
pub const SEALED_ENV_NAMES: &[&str] = &[
    "CUDA_VISIBLE_DEVICES",
    "CUDA_DEVICE_ORDER",
    "OMP_NUM_THREADS",
    "TMPDIR",
    "CUDA_CACHE_PATH",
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
    /// Open an additional concurrent `executor-api` lane connection on a node-wide multi-lane
    /// `cozy-runtime` daemon (`cozy-creator#4346`, Phase 3). Sent only to an executor whose
    /// `Hello` advertises `multi_lane > 0`.
    OpenLane(OpenLane),
    /// Evict all in-memory transient caches (Tier-0 stage memo, pre-encode cache, queued
    /// project-scoped preparations) associated with an encrypted/private project when that
    /// project locks or closes (`cl-1416` / RB-3).
    ForgetProject(ForgetProject),
    /// Tier 2 cooperative step-boundary VMM yield request (`xs-262`, Owner decision 2026-12-18):
    /// asks the active invoke `request_id` to pause at its next denoising step boundary, unmap
    /// its `varena` VMM weight slabs to pinned host RAM, and emit `Event::Yielded` until
    /// `Command::Resume` arrives. Consumed out of band, without a command reply.
    Yield(Yield),
    /// Resume a previously yielded invoke `request_id` (`xs-262`, Owner decision 2026-12-18),
    /// remapping its `varena` VMM weights from pinned host RAM and continuing from the paused step.
    /// Consumed out of band, without a command reply.
    Resume(Resume),
    /// Out-of-band update telling a multi-lane `cozy-runtime` daemon which logical GPU ordinals
    /// are currently held or reserved by Engine for external executors (e.g. standalone
    /// `cozy-llama` or other runs outside this daemon's lane), so `TePlacementRouter` never
    /// grabs a peer GPU owned by Engine (`cl-1414` SC-8). Consumed out of band, without a reply.
    ExternalGpus(ExternalGpus),
}

impl Command {
    /// Every `cmd` Engine sends.
    pub const NAMES: [&'static str; 15] = [
        "hello",
        "start",
        "load",
        "prepare_request",
        "cancel",
        "invoke",
        "map",
        "preview",
        "release",
        "prewarm",
        "open_lane",
        "forget_project",
        "yield",
        "resume",
        "external_gpus",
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
            "invoke" => Command::Invoke(Box::new(one(fields)?)),
            "map" => Command::Map(one(fields)?),
            "preview" => Command::Preview(one(fields)?),
            "release" => Command::Release(one(fields)?),
            "prewarm" => Command::Prewarm(Box::new(one(fields)?)),
            "open_lane" => Command::OpenLane(one(fields)?),
            "forget_project" => Command::ForgetProject(one(fields)?),
            "yield" => Command::Yield(one(fields)?),
            "resume" => Command::Resume(one(fields)?),
            "external_gpus" => Command::ExternalGpus(one(fields)?),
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
            Self::Invoke(_) => "invoke",
            Self::Map(_) => "map",
            Self::Preview(_) => "preview",
            Self::Release(_) => "release",
            Self::Prewarm(_) => "prewarm",
            Self::OpenLane(_) => "open_lane",
            Self::ForgetProject(_) => "forget_project",
            Self::Yield(_) => "yield",
            Self::Resume(_) => "resume",
            Self::ExternalGpus(_) => "external_gpus",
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

/// Request an active invoke `request_id` to pause at its next step boundary and unmap VMM slabs
/// (`xs-262` Tier 2, Owner decision 2026-12-18).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Yield {
    pub request_id: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub reason: String,
}

/// Resume a previously yielded invoke `request_id` (`xs-262` Tier 2, Owner decision 2026-12-18).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Resume {
    pub request_id: String,
}

/// Authoritative set of logical GPU ordinals currently held or reserved by Engine outside this
/// `cozy-runtime` daemon (e.g. standalone `cozy-llama` or isolated workers, `cl-1414` SC-8).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ExternalGpus {
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub busy_devices: Vec<i32>,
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
    /// Construction key as Engine passed it in `Load::construction` (or a runtime-owned sidecar
    /// key such as `"sidecar-llm:<digest>"` when `checkpoints` is populated).
    #[serde(skip_serializing_if = "String::is_empty")]
    pub construction: String,
    /// Physical GPU ordinal (within this executor's visible CUDA devices) holding this entry.
    pub gpu: u32,
    /// Authoritative residency tier (`gpu`, `ram`, or `cold`).
    pub tier: ResidencyTier,
    /// Optional checkpoint manifest digests (`sha256:<hex>`) for models loaded outside Engine's
    /// `Load` plan (e.g., `cozy-llama` sidecar text encoders / VLMs warm on a GPU).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub checkpoints: Vec<String>,
    /// True when the executor unloaded the construction handle (e.g. `cozy-llama` `Map(Ram)` into
    /// `pinned_host_cache`), so Engine must send `Command::Load` again before invoking it while
    /// still advertising its Host-RAM residency tier.
    #[serde(skip_serializing_if = "is_false")]
    pub needs_load: bool,
}

/// Open an additional concurrent `executor-api` lane stream on a node-wide `cozy-runtime` daemon
/// (`cozy-creator#4346`, Phase 3). The daemon connects back to `socket` on a dedicated lane worker
/// thread sharing the daemon's `GpuMemoryAuthority`, `GpuLaneScheduler`, and global host-RAM pool.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct OpenLane {
    /// Listening IPC endpoint bound by Engine for this lane.
    pub socket: PathBuf,
    /// Optional human-readable lane identifier (e.g. `"gpu-0"`, `"gang-0-1"`).
    #[serde(skip_serializing_if = "String::is_empty")]
    pub lane_id: String,
    /// Optional target GPU devices for this lane (e.g. `"0"`, `"1"`, `"0,1"`).
    #[serde(skip_serializing_if = "String::is_empty")]
    pub devices: String,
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

/// One model's construction: its class, where its weights are, and how to fill them. A
/// weightless binding names only its release and an empty `model_class`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Binding {
    pub application: String,
    pub package_interface: String,
    pub model_class: String,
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

/// A frame the executor sends unasked: `progress`, `request`, `quiesced`, or `yielded`; a reply has none.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Event {
    Progress,
    Request,
    /// Sent by a multi-lane daemon worker thread right before closing a lane stream after its
    /// active execution lease has been released (`cl-1415` / RB-5).
    Quiesced,
    /// Tier 2 cooperative step-boundary yield status (`xs-262`).
    Yielded,
    #[serde(other)]
    Unknown,
}

/// Typed execution phase carried on `Event::Progress` frames so Engine can gate Tier 1 shared-GPU
/// co-tenancy without fragile substring matching on human-readable `stage` strings (`cl-1414` SC-7).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProgressPhase {
    Encode,
    Denoise,
    Decode,
    PeakVram,
    #[serde(other)]
    Unknown,
}

impl ProgressPhase {
    /// Returns `true` when this phase represents a peak-VRAM spike (VAE decode / upscaling /
    /// muxing) during which Tier 1 interactive co-tenancy must defer.
    pub fn is_peak(self) -> bool {
        matches!(self, Self::Decode | Self::PeakVram)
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
    /// Linux OS thread ID (`gettid`) of the worker thread serving this lane (`cl-1415` / RB-4);
    /// `0` on non-Linux or older binaries.
    #[serde(skip_serializing_if = "is_zero")]
    pub tid: u32,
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
    /// Node-wide multi-lane daemon capability (`cozy-creator#4346`, Phase 3): `1` when this
    /// `cozy-runtime` owns GPUs `0..N-1` with in-process multi-lane worker dispatch and Ulysses
    /// gang scheduling (`Command::OpenLane`); `0` on older single-GPU binaries.
    #[serde(skip_serializing_if = "is_zero")]
    pub multi_lane: u32,
    /// Truthful, code-derived multi-GPU parallel capabilities supported by this runtime binary.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub parallel_capabilities: Vec<ParallelCapability>,
    /// Executor-visible logical GPU ordinals currently designated by `TePlacementRouter` as
    /// preferred/dedicated multi-TE cache GPUs (e.g. `[3]` on 4x nodes, `[7]` on 8x nodes).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub dedicated_te_gpus: Vec<i32>,
    /// Tier 2 cooperative step-boundary VMM yield capability (`xs-262`): `1` when this executor
    /// handles out-of-band `Command::Yield` / `Command::Resume` and emits `Event::Yielded`.
    #[serde(skip_serializing_if = "is_zero")]
    pub step_yield: u32,
    /// Out-of-band external GPU busy-set capability (`cl-1414` SC-8): `1` when this node daemon
    /// handles `Command::ExternalGpus` without desynchronizing its control socket.
    #[serde(skip_serializing_if = "is_zero")]
    pub external_gpus: u32,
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
}

/// The result document the invoke wrote to its spool (`RESULT_DOCUMENT`): its digest and length.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResultRef {
    pub digest: String,
    pub length: u64,
}

/// An invocation's typed outcome: its terminal, origin, code and message.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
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

/// A saved output Engine encodes after the reply: its raw spool snapshot, codec and facts.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct HostFrame {
    pub handle: String,
    pub codec: String,
    pub raw: String,
    pub raw_bytes: u64,
    #[serde(default)]
    pub media_type: String,
    #[serde(default)]
    pub facts: BTreeMap<String, Value>,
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
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub frames: Vec<HostFrame>,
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
    /// Optional typed execution phase for `Event::Progress` (`cl-1414` SC-7).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase: Option<ProgressPhase>,
    /// `Event::Yielded`: VMM bytes reclaimed at the step boundary (`xs-262`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub freed_bytes: Option<u64>,
    /// `Event::Yielded`: 0-based denoising step index completed before pausing (`xs-262`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_idx: Option<u64>,
    /// `Event::Yielded`: outcome (`"yielded"`, `"completed"`, `"cancelled"`, `"unsupported"`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub yield_status: String,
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
    /// A deviceless root's GPUs end (`Context.release_gpus()`).
    GpuRelease(GpuRelease),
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

/// A deviceless root giving up its GPUs; it has no fields.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GpuRelease {}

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
                tid: 0,
                runtime_version: "0.50.0".into(),
                tensorfs_version: "0.28.0".into(),
                sealed: sealed.clone(),
                previews: 1,
                releases: 1,
                prewarms: 1,
                multi_lane: 1,
                parallel_capabilities: Vec::new(),
                dedicated_te_gpus: Vec::new(),
                step_yield: 1,
                external_gpus: 1,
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
    fn open_lane_multi_lane_hello_and_target_devices_roundtrip_and_compat() {
        let cmd = Command::OpenLane(OpenLane {
            socket: PathBuf::from("/tmp/lane-1.sock"),
            lane_id: "gpu-1".into(),
            devices: "1".into(),
        });
        assert_eq!(cmd.name(), "open_lane");
        assert!(Command::NAMES.contains(&"open_lane"));
        let wire = serde_json::to_vec(&cmd).expect("encode open_lane");
        let decoded = Command::decode(&wire).expect("decode open_lane");
        assert!(matches!(
            decoded,
            Command::OpenLane(OpenLane { socket, lane_id, devices })
                if socket == PathBuf::from("/tmp/lane-1.sock")
                    && lane_id == "gpu-1"
                    && devices == "1"
        ));

        // Legacy Hello without `multi_lane` decodes cleanly with `multi_lane == 0`.
        let legacy_hello: Frame = serde_json::from_slice(
            br#"{"reply":"hello","ok":true,"pid":77,"previews":1,"releases":1,"prewarms":1}"#,
        )
        .expect("decode legacy hello");
        assert_eq!(legacy_hello.hello.multi_lane, 0);
        // Zero `multi_lane` is omitted on the wire for clean backward compatibility.
        let legacy_json = serde_json::to_value(&legacy_hello).expect("serialize legacy hello");
        assert!(legacy_json.get("multi_lane").is_none());

        // Invoke without `target_devices` decodes cleanly with empty `target_devices`.
        let legacy_invoke = Command::decode(
            br#"{"cmd":"invoke","request_id":"r1","construction":"c1","entrypoint":"run","spool":"/tmp/s"}"#,
        )
        .expect("decode legacy invoke");
        match legacy_invoke {
            Command::Invoke(inv) => assert!(inv.target_devices.is_empty()),
            other => panic!("expected Invoke, got {other:?}"),
        }

        // Invoke with `target_devices: [0, 1]` round-trips cleanly.
        let gang_invoke = Command::decode(
            br#"{"cmd":"invoke","request_id":"r2","construction":"c2","entrypoint":"run","spool":"/tmp/s","target_devices":[0,1]}"#,
        )
        .expect("decode gang invoke");
        match gang_invoke {
            Command::Invoke(inv) => assert_eq!(inv.target_devices, vec![0, 1]),
            other => panic!("expected Invoke, got {other:?}"),
        }

        // Hello with `parallel_capabilities` omits empty vec and round-trips populated entries.
        assert!(legacy_hello.hello.parallel_capabilities.is_empty());
        assert!(legacy_json.get("parallel_capabilities").is_none());
        let cap = ParallelCapability {
            family: "minimax-h3".into(),
            entrypoints: vec!["generate".into(), "ref2va_segment".into()],
            supported_degrees: vec![1, 2, 3, 4],
            min_tokens_nvlink: 10_000,
            min_tokens_pcie: 24_000,
        };
        let cap_hello = Frame {
            reply: "hello".into(),
            ok: true,
            hello: Hello {
                multi_lane: 1,
                parallel_capabilities: vec![cap.clone()],
                dedicated_te_gpus: vec![3],
                ..Hello::default()
            },
            ..Frame::default()
        };
        let cap_wire = serde_json::to_vec(&cap_hello).expect("encode cap hello");
        let cap_decoded: Frame = serde_json::from_slice(&cap_wire).expect("decode cap hello");
        assert_eq!(cap_decoded.hello.parallel_capabilities, vec![cap]);
        assert_eq!(cap_decoded.hello.dedicated_te_gpus, vec![3]);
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

        // Full multi-GPU snapshot round-trips every tier, checkpoint list, and `needs_load`.
        let entries = vec![
            ResidentModel {
                construction: "gpu-h3".into(),
                gpu: 0,
                tier: ResidencyTier::Gpu,
                checkpoints: vec![],
                needs_load: false,
            },
            ResidentModel {
                construction: "gpu-qwen".into(),
                gpu: 1,
                tier: ResidencyTier::Ram,
                checkpoints: vec![],
                needs_load: true,
            },
            ResidentModel {
                construction: "gpu-flux".into(),
                gpu: 0,
                tier: ResidencyTier::Cold,
                checkpoints: vec![],
                needs_load: false,
            },
            ResidentModel {
                construction: "sidecar-llm:sha256:abc".into(),
                gpu: 1,
                tier: ResidencyTier::Gpu,
                checkpoints: vec!["sha256:abc".into()],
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
}

