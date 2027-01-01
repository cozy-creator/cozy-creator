//! Generic Unix-socket external GPU lease arbiter client (`cozy-arbiter/1`, `cr-721`).
//!
//! Allows an external coordinator (workstation arbiter, cluster manager, etc.) to:
//! - grant per-engine GPU slices (`gpu_indices`, `vram_cap_bytes`, `time_slice_ms`),
//! - request cooperative step-boundary yields (`Yield -> Resize(W -> 0) -> Released`),
//! - receive periodic heartbeats (`active_lease_id`, `idle_secs`, `vram_bytes_used`),
//! - reclaim VRAM voluntarily after idle timeouts (`--idle-vram-release-secs`), and
//! - initiate clean process parking (`ParkNow` or `--idle-exit-secs`).
//!
//! Framing: `[u32 big-endian payload_len]` (max [`MAX_FRAME_BYTES`] = 65,536 bytes) + UTF-8 JSON.

use std::fmt;
use std::io::{self, Read, Write};
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::scheduler::types::{ExternalGpuLease, Priority};

/// Wire protocol version implemented by this client (`cozy-arbiter/1`).
pub const PROTOCOL_VERSION: u32 = 1;
/// Hard frame payload limit (bytes); frames larger than this are rejected loudly.
pub const MAX_FRAME_BYTES: usize = 65_536;
/// Fallback heartbeat interval when the server reports `heartbeat_interval_ms == 0`.
pub const DEFAULT_HEARTBEAT_INTERVAL_MS: u64 = 5_000;
/// Default timeout for the initial `Hello` / `Welcome` handshake.
pub const DEFAULT_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);
/// Default initial backoff when `Denied` specifies `retry_after_ms: Some(0)`.
pub const DEFAULT_BASE_BACKOFF: Duration = Duration::from_millis(50);
/// Default upper bound on `Denied { retry_after_ms }` backoff sleeps.
pub const DEFAULT_MAX_BACKOFF: Duration = Duration::from_secs(5);
/// Default write timeout on the arbiter stream socket so a stalled peer never wedges callers.
#[cfg(unix)]
const DEFAULT_WRITE_TIMEOUT: Duration = Duration::from_secs(5);
/// Default cooperative drain budget (ms) when `ParkNow` arrives with an active lease.
#[cfg(unix)]
const DEFAULT_PARK_DRAIN_MS: u64 = 5_000;
/// Bounded recheck interval while a withheld lease release awaits exit of stuck GPU worker(s)
/// (in case OS exit notification is unavailable or a test probe clears externally).
#[cfg(unix)]
const PENDING_RELEASE_RECHECK_INTERVAL: Duration = Duration::from_millis(500);

/// Lease scheduling priority matching `cozy-arbiter/1` (`Flex < Regular < High`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LeasePriority {
    Flex,
    Regular,
    High,
}

impl From<Priority> for LeasePriority {
    fn from(priority: Priority) -> Self {
        match priority {
            Priority::Interactive => Self::High,
            Priority::Normal => Self::Regular,
            Priority::Batch => Self::Flex,
        }
    }
}

fn is_false(v: &bool) -> bool {
    !*v
}

/// Engine -> Arbiter wire message (`cozy-arbiter/1`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ClientMsg {
    Hello {
        protocol_version: u32,
        engine_version: String,
        pid: u32,
        /// Explicitly advertises lease-scoped GPU worker lifecycle (zero workers when unleased).
        #[serde(default)]
        lease_scoped_workers: bool,
        /// Explicitly advertises whether this engine handles `expand_available` notifications.
        #[serde(default)]
        supports_expand: bool,
        /// Optional capability opt-in for per-GPU partial yield and opportunistic multi-GPU
        /// expansion (`ExpandAvailable`).
        #[serde(default, skip_serializing_if = "is_false")]
        supports_partial_yield: bool,
        /// Optional capability opt-in for live elastic VRAM shrinking
        /// (`ShrinkVram` / `VramShrunk` / `ExpandVram`).
        #[serde(default, skip_serializing_if = "is_false")]
        supports_vram_shrink: bool,
    },
    AcquireLease {
        request_id: String,
        min_vram_bytes: u64,
        ideal_vram_bytes: u64,
        #[serde(default)]
        gpu_count: u32,
        /// Optional minimum GPU count enabling immediate partial grant when fewer than
        /// `ideal_gpus` are free.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        min_gpus: Option<u32>,
        /// Optional ideal GPU count for opportunistic multi-GPU burst and re-expansion.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        ideal_gpus: Option<u32>,
        priority: LeasePriority,
    },
    Released {
        lease_id: String,
        resumable: bool,
        vram_bytes_remaining: u64,
    },
    /// Cooperative acknowledgement after honoring a per-GPU partial [`ServerMsg::Yield`]
    /// (`Resize(W -> W - K)`), releasing only the specified subset of GPUs while keeping the
    /// remainder of `lease_id` active.
    PartialReleased {
        lease_id: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        released_gpu_uuids: Vec<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        released_gpu_indices: Vec<u32>,
        #[serde(default)]
        vram_bytes_remaining: u64,
    },
    /// Cooperative acknowledgement after honoring [`ServerMsg::ShrinkVram`] (or voluntarily
    /// lowering a lease's VRAM cap), committing `vram_cap_bytes` on the specified GPU(s).
    VramShrunk {
        lease_id: String,
        vram_cap_bytes: u64,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        gpu_indices: Vec<u32>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        gpu_uuids: Vec<String>,
    },
    Release {
        lease_id: String,
        vram_bytes_remaining: u64,
    },
    Heartbeat {
        active_lease_id: Option<String>,
        idle_secs: u64,
        vram_bytes_used: u64,
    },
}

/// Host GPU metadata optionally advertised in `ServerMsg::Welcome.gpus` so an arbiter-managed
/// engine booting under cgroup device gating (`initial_mask = 0`, where NVML sees 0 devices)
/// still discovers full GPU inventory without opening `/dev/nvidia<minor>`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WelcomeGpuInfo {
    pub index: u32,
    pub uuid: String,
    #[serde(default)]
    pub model_name: String,
    #[serde(default)]
    pub total_vram_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pci_bus_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compute_cap: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub driver_version: Option<String>,
}

/// Arbiter -> Engine wire message (`cozy-arbiter/1`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ServerMsg {
    Welcome {
        protocol_version: u32,
        server_version: String,
        heartbeat_interval_ms: u64,
        /// Optional stable per-GPU VRAM share (bytes) advertised for this engine instance.
        /// Omitted by arbiters that do not partition cards into fixed fractional shares.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        vram_share_bytes: Option<u64>,
        /// Optional host GPU inventory advertised by arbiters that gate `/dev/nvidia<minor>`
        /// access until a lease is granted.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        gpus: Vec<WelcomeGpuInfo>,
    },
    Grant {
        request_id: String,
        lease_id: String,
        gpu_indices: Vec<u32>,
        vram_cap_bytes: u64,
        time_slice_ms: u64,
    },
    Denied {
        request_id: String,
        reason: String,
        retry_after_ms: Option<u64>,
    },
    Yield {
        lease_id: String,
        deadline_ms: u64,
        reason: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        gpu_indices: Vec<u32>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        gpu_uuids: Vec<String>,
    },
    /// Cooperative VRAM shrink notice instructing the engine to reduce its live VRAM footprint
    /// to at most `target_vram_cap_bytes` within `deadline_ms` and reply with
    /// [`ClientMsg::VramShrunk`].
    ShrinkVram {
        lease_id: String,
        target_vram_cap_bytes: u64,
        deadline_ms: u64,
        reason: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        gpu_indices: Vec<u32>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        gpu_uuids: Vec<String>,
    },
    /// Opportunistic VRAM cap expansion raising the hard VRAM cap on the listed GPU(s)
    /// (or all GPUs in `lease_id` when empty) to `new_vram_cap_bytes`.
    ExpandVram {
        lease_id: String,
        new_vram_cap_bytes: u64,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        gpu_indices: Vec<u32>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        gpu_uuids: Vec<String>,
    },
    /// Opportunistic multi-GPU expansion grant notifying the engine that additional GPU(s)
    /// have been reserved on `lease_id` for `Resize(W -> W + K)`.
    ExpandAvailable {
        lease_id: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        gpu_uuids: Vec<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        gpu_indices: Vec<u32>,
        vram_cap_bytes: u64,
    },
    ParkNow {
        reason: String,
    },
    Error {
        message: String,
    },
    /// Forward-compatible fallback for unrecognized `type` tags from newer arbiters so unknown
    /// future notifications are skipped cleanly without dropping the socket.
    #[serde(other, skip_serializing)]
    Unknown,
}

/// Encode a `cozy-arbiter/1` frame: `[u32 BE len]` + UTF-8 JSON payload.
/// Rejects payloads larger than [`MAX_FRAME_BYTES`] loudly.
pub fn encode_frame<T: Serialize>(msg: &T) -> io::Result<Vec<u8>> {
    let payload = serde_json::to_vec(msg).map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("arbiter frame JSON encode error: {e}"),
        )
    })?;
    if payload.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "arbiter frame payload must not be empty",
        ));
    }
    if payload.len() > MAX_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "arbiter frame length {} exceeds maximum {MAX_FRAME_BYTES} bytes",
                payload.len()
            ),
        ));
    }
    let mut framed = Vec::with_capacity(4 + payload.len());
    framed.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    framed.extend_from_slice(&payload);
    Ok(framed)
}

/// Write one length-prefixed JSON frame to `writer`.
pub fn write_frame<W: Write, T: Serialize>(writer: &mut W, msg: &T) -> io::Result<()> {
    let framed = encode_frame(msg)?;
    writer.write_all(&framed)?;
    writer.flush()
}

/// Read one length-prefixed UTF-8 JSON frame from `reader`.
///
/// Returns `Ok(None)` ONLY on clean EOF at a frame boundary (zero bytes read of the length
/// header). Rejects zero-length frames, frames exceeding [`MAX_FRAME_BYTES`], truncated reads,
/// non-UTF-8 payloads, and invalid JSON loudly.
pub fn read_frame<R: Read, T: DeserializeOwned>(reader: &mut R) -> io::Result<Option<T>> {
    let mut header = [0u8; 4];
    let mut filled = 0usize;
    while filled < 4 {
        match reader.read(&mut header[filled..]) {
            Ok(0) => {
                if filled == 0 {
                    return Ok(None);
                }
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    format!("truncated arbiter frame header ({filled}/4 bytes)"),
                ));
            }
            Ok(n) => filled += n,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        }
    }
    let len = u32::from_be_bytes(header) as usize;
    if len == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid arbiter frame: zero-length payload",
        ));
    }
    if len > MAX_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("oversized arbiter frame: {len} bytes exceeds limit {MAX_FRAME_BYTES}"),
        ));
    }
    let mut payload = vec![0u8; len];
    reader.read_exact(&mut payload)?;
    let text = std::str::from_utf8(&payload).map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid UTF-8 in arbiter frame: {e}"),
        )
    })?;
    let parsed = serde_json::from_str(text).map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid JSON in arbiter frame: {e}"),
        )
    })?;
    Ok(Some(parsed))
}

/// Configuration for [`ArbiterClient`].
#[derive(Clone, Debug)]
pub struct ArbiterClientConfig {
    pub socket_path: PathBuf,
    pub engine_version: String,
    pub handshake_timeout: Duration,
    pub base_backoff: Duration,
    pub max_backoff: Duration,
    pub idle_vram_release: Option<Duration>,
    pub idle_exit: Option<Duration>,
}

impl ArbiterClientConfig {
    pub fn new(socket_path: impl Into<PathBuf>) -> Self {
        Self {
            socket_path: socket_path.into(),
            engine_version: ::api::version().to_owned(),
            handshake_timeout: DEFAULT_HANDSHAKE_TIMEOUT,
            base_backoff: DEFAULT_BASE_BACKOFF,
            max_backoff: DEFAULT_MAX_BACKOFF,
            idle_vram_release: None,
            idle_exit: None,
        }
    }
}

/// Parameters for one `AcquireLease` request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeaseRequest {
    pub min_vram_bytes: u64,
    pub ideal_vram_bytes: u64,
    pub gpu_count: u32,
    pub min_gpus: Option<u32>,
    pub ideal_gpus: Option<u32>,
    pub priority: LeasePriority,
}

/// Granted GPU lease returned by the arbiter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeaseGrant {
    pub lease_id: String,
    pub gpu_indices: Vec<u32>,
    pub vram_cap_bytes: u64,
    pub time_slice_ms: u64,
}

impl From<LeaseGrant> for ExternalGpuLease {
    fn from(g: LeaseGrant) -> Self {
        Self {
            lease_id: g.lease_id,
            gpu_indices: g.gpu_indices,
            vram_cap_bytes: g.vram_cap_bytes,
            gpu_vram_caps: std::collections::BTreeMap::new(),
            time_slice_ms: g.time_slice_ms,
            requested_ideal_gpus: 0,
        }
    }
}

/// Server metadata captured from the `Welcome` handshake response.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WelcomeInfo {
    pub protocol_version: u32,
    pub server_version: String,
    pub heartbeat_interval_ms: u64,
    pub vram_share_bytes: Option<u64>,
    pub gpus: Vec<WelcomeGpuInfo>,
}

/// Errors returned by [`ArbiterClient::acquire_lease`].
#[derive(Debug)]
pub enum ArbiterError {
    Denied { reason: String },
    Canceled,
    Parked { reason: String },
    Io(io::Error),
}

impl fmt::Display for ArbiterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Denied { reason } => write!(f, "external GPU arbiter denied lease: {reason}"),
            Self::Canceled => write!(f, "external GPU lease request canceled"),
            Self::Parked { reason } => write!(f, "external GPU arbiter requested park: {reason}"),
            Self::Io(err) => write!(f, "external GPU arbiter I/O error: {err}"),
        }
    }
}

impl std::error::Error for ArbiterError {}

impl From<io::Error> for ArbiterError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

/// Wakeable cancellation handle for interrupting in-flight lease acquisition and `Denied` backoff.
#[derive(Clone, Default)]
pub struct CancelHandle {
    inner: Arc<(Mutex<CancelInner>, Condvar)>,
}

#[derive(Default)]
struct CancelInner {
    canceled: bool,
    wakers: Vec<Arc<Condvar>>,
}

impl CancelHandle {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        let wakers = {
            let mut guard = self.inner.0.lock().unwrap_or_else(|e| e.into_inner());
            if guard.canceled {
                return;
            }
            guard.canceled = true;
            std::mem::take(&mut guard.wakers)
        };
        self.inner.1.notify_all();
        for w in wakers {
            w.notify_all();
        }
    }

    pub fn is_canceled(&self) -> bool {
        self.inner.0.lock().unwrap_or_else(|e| e.into_inner()).canceled
    }

    #[cfg(unix)]
    fn register_waker(&self, waker: Arc<Condvar>) {
        let already = {
            let mut guard = self.inner.0.lock().unwrap_or_else(|e| e.into_inner());
            if guard.canceled {
                true
            } else {
                guard.wakers.push(Arc::clone(&waker));
                false
            }
        };
        if already {
            waker.notify_all();
        }
    }
}

/// Live engine status reported in periodic `Heartbeat` frames and evaluated for idle release/exit.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ArbiterRuntimeStatus {
    pub active_lease_id: Option<String>,
    pub idle_duration: Duration,
    /// Monotonic idle episode counter incremented each time active/waiting GPU work drains to 0.
    pub idle_episode: u64,
    pub vram_bytes_used: u64,
    pub has_active_or_waiting_work: bool,
}

/// Outcome of handling a full `ServerMsg::Yield` via scheduler `Resize(W -> 0)` + worker teardown.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct YieldReleaseOutcome {
    /// True if `lease_id` matched our currently held lease.
    pub active_matched: bool,
    /// True when yielded GPU run(s) paused cleanly with resumable step-boundary checkpoints.
    pub resumable: bool,
    /// Observed VRAM bytes remaining after worker retirement.
    pub vram_bytes_remaining: u64,
    /// True ONLY when every GPU worker process has exited cleanly. If false (e.g. a worker is
    /// still stuck in uninterruptible kernel D-state), `ArbiterClient` holds back `Released` /
    /// `Release` and completes it automatically once all stuck worker processes exit.
    pub all_workers_exited: bool,
}

/// Outcome of a voluntary idle VRAM/lease release attempt.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IdleReleaseOutcome {
    pub lease_id: Option<String>,
    pub vram_bytes_remaining: u64,
    pub all_workers_exited: bool,
}

/// Outcome of attempting to complete a withheld lease release (`PendingLeaseRelease`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PendingReleaseCompletion {
    /// One or more retired GPU worker processes remain stuck/unproven; keep waiting.
    StillBlocked,
    /// The lease was already released or superseded by another lease; drop the pending entry
    /// without sending a stale wire frame.
    Superseded,
    /// All retired GPU workers proved OS exit and the scheduler committed the release.
    Ready { vram_bytes_remaining: u64 },
}

/// Outcome of handling a per-GPU partial `ServerMsg::Yield` (`Resize(W -> W - K)`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PartialYieldOutcome {
    /// True if `lease_id` matched our currently held lease.
    pub active_matched: bool,
    /// True if no valid non-zero width remained so the entire lease was released (emit `Released`
    /// instead of `PartialReleased`).
    pub full_release: bool,
    /// True when yielded GPU run(s) paused cleanly with resumable step-boundary checkpoints.
    pub resumable: bool,
    /// All container-local GPU indices actually released (may include extra GPUs dropped to hit a
    /// discrete valid Ulysses width, e.g. `[2, 3]` when shrinking `[0, 1, 2, 3] -> [0, 1]`).
    pub released_gpu_indices: Vec<u32>,
    /// Physical GPU UUIDs corresponding to `released_gpu_indices`.
    pub released_gpu_uuids: Vec<String>,
    /// Observed VRAM bytes remaining on the released GPU(s) after worker retirement.
    pub vram_bytes_remaining: u64,
    /// True ONLY when every retired GPU worker process on the released GPU(s) proved OS exit.
    /// If false (e.g. a worker is stuck in kernel D-state), `ArbiterClient` holds back
    /// `PartialReleased` (or fallback `Released`) and completes it once all stuck worker
    /// processes exit.
    pub all_workers_exited: bool,
}

/// Runtime hooks connecting [`ArbiterClient`] to `Engine::NodeScheduler` and process shutdown.
pub trait ArbiterHooks: Send + Sync + 'static {
    fn runtime_status(&self) -> ArbiterRuntimeStatus;

    /// Called synchronously on the reader thread immediately when `ServerMsg::Grant` matches an
    /// active (uncanceled) `AcquireLease`, strictly BEFORE the next wire frame (e.g. `Yield`)
    /// is read. Implementations MUST NOT block.
    fn on_lease_granted(&self, _grant: &LeaseGrant) {}

    /// Cooperative full-lease yield (`Resize(W -> 0)` + drop resident weights + optional VRAM scrub).
    /// Must clear the active lease from scheduler state before returning, without re-acquiring yet.
    fn on_yield(&self, lease_id: &str, deadline_ms: u64, reason: &str) -> YieldReleaseOutcome;

    /// Cooperative per-GPU partial yield (`Resize(W -> W - K)`).
    /// Default implementation falls back cleanly to [`Self::on_yield`] with `full_release = true`.
    fn on_partial_yield(
        &self,
        lease_id: &str,
        deadline_ms: u64,
        reason: &str,
        _gpu_indices: &[u32],
        _gpu_uuids: &[String],
    ) -> PartialYieldOutcome {
        let full = self.on_yield(lease_id, deadline_ms, reason);
        PartialYieldOutcome {
            active_matched: full.active_matched,
            full_release: true,
            resumable: full.resumable,
            released_gpu_indices: Vec::new(),
            released_gpu_uuids: Vec::new(),
            vram_bytes_remaining: full.vram_bytes_remaining,
            all_workers_exited: full.all_workers_exited,
        }
    }

    /// Called strictly AFTER `ClientMsg::Released` or voluntary `ClientMsg::Release` has been
    /// written on the wire, allowing the scheduler to re-acquire a lease for paused/queued work.
    fn after_lease_released(&self) {}

    /// Called strictly AFTER `ClientMsg::PartialReleased` has been written on the wire.
    fn after_partial_yield_released(&self) {}

    /// Called when `ServerMsg::ExpandAvailable` grants additional GPU(s) on an active lease.
    /// Implementations MUST NOT block.
    fn on_expand_available(
        &self,
        _lease_id: &str,
        _gpu_indices: &[u32],
        _gpu_uuids: &[String],
        _vram_cap_bytes: u64,
    ) {
    }

    /// Called when `ServerMsg::ShrinkVram` requests live step-boundary VRAM cap reduction.
    /// Implementations MUST NOT block `arbiter-ops` (so any subsequent `Yield` escalation is
    /// processed immediately); send [`ArbiterClient::send_vram_shrunk`] using `conn_gen` once
    /// workers commit the new cap.
    #[allow(clippy::too_many_arguments)]
    fn on_shrink_vram(
        &self,
        _conn_gen: u64,
        _lease_id: &str,
        _target_vram_cap_bytes: u64,
        _deadline_ms: u64,
        _reason: &str,
        _gpu_indices: &[u32],
        _gpu_uuids: &[String],
    ) {
    }

    /// Called when `ServerMsg::ExpandVram` raises the per-GPU VRAM cap.
    /// Implementations MUST NOT block.
    fn on_expand_vram(
        &self,
        _lease_id: &str,
        _new_vram_cap_bytes: u64,
        _gpu_indices: &[u32],
        _gpu_uuids: &[String],
    ) {
    }

    /// Voluntary idle VRAM release. When idle with no active/queued/paused work, drops resident
    /// weights, clears any active lease, and returns `Some((released_lease_id, vram_remaining))`.
    fn on_idle_vram_release(&self) -> Option<(Option<String>, u64)>;

    /// Voluntary idle release variant that reports whether all worker processes proved OS exit
    /// (allowing `ArbiterClient` to defer `ClientMsg::Release` until stuck processes exit).
    fn on_idle_vram_release_outcome(&self) -> Option<IdleReleaseOutcome> {
        self.on_idle_vram_release()
            .map(|(lease_id, vram_bytes_remaining)| IdleReleaseOutcome {
                lease_id,
                vram_bytes_remaining,
                all_workers_exited: true,
            })
    }

    /// Re-check a withheld full lease release (`lease_id`) whose workers had not yet exited.
    /// Returns [`PendingReleaseCompletion::Ready`] once every stuck worker process is confirmed
    /// gone and the scheduler has marked `lease_id` released, [`PendingReleaseCompletion::Superseded`]
    /// if `lease_id` is no longer the active lease, or [`PendingReleaseCompletion::StillBlocked`]
    /// while any process remains stuck.
    fn try_complete_pending_release(&self, _lease_id: &str) -> PendingReleaseCompletion {
        PendingReleaseCompletion::StillBlocked
    }

    /// Re-check a withheld partial lease release (`lease_id`, `released_gpu_indices`) whose
    /// retired GPU worker process(es) had not yet exited. Returns [`PendingReleaseCompletion::Ready`]
    /// once every stuck retired worker is confirmed gone and the scheduler has committed
    /// `ExternalLeasePartialReleased`, [`PendingReleaseCompletion::Superseded`] if `lease_id` is
    /// no longer the active lease, or [`PendingReleaseCompletion::StillBlocked`] while any
    /// retired worker process remains stuck.
    fn try_complete_pending_partial_release(
        &self,
        _lease_id: &str,
        _released_gpu_indices: &[u32],
    ) -> PendingReleaseCompletion {
        PendingReleaseCompletion::StillBlocked
    }

    /// How long nothing has used the machine, with or without a GPU; none while something does. `--idle-exit-secs` ends it once
    /// that's long enough.
    fn unused_for(&self) -> Option<Duration> {
        Some(Duration::MAX)
    }

    /// Clean park shutdown (`ServerMsg::ParkNow` or `--idle-exit-secs`). Invoked at most once
    /// on a dedicated shutdown thread (NEVER inline on `arbiter-ops` or `arbiter-hb`, preventing
    /// AB-BA lock inversion with `Service::stop()`).
    ///
    /// Return `true` if shutdown proceeded, or `false` if `idle_exit_timeout` deferred because
    /// work became active (in which case the client clears its park fence and invokes
    /// [`Self::on_idle_exit_deferred`]).
    fn on_park_now(&self, reason: &str) -> bool;

    /// Invoked after a deferred `idle_exit_timeout` clears the client's park fence so the
    /// scheduler immediately retries lease acquisition for any GPU work submitted during the
    /// deferral window (`P1-2`).
    fn on_idle_exit_deferred(&self) {}

    /// Invoked on `arbiter-ops` when the arbiter socket unexpectedly hits EOF or read/write error
    /// so the scheduler can pause active GPU work and drop the stale lease while reconnecting.
    fn on_disconnected(&self, _reason: &str) {}

    /// Invoked on `arbiter-ops` after the background reconnect loop re-establishes the arbiter
    /// Unix socket and completes a fresh `Hello`/`Welcome` handshake so paused/queued GPU work
    /// immediately re-acquires a lease and resumes cleanly.
    fn on_reconnected(&self) {}
}

#[cfg(unix)]
mod imp {
    use super::*;
    use std::collections::BTreeMap;
    use std::net::Shutdown;
    use std::os::unix::net::UnixStream;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::mpsc;
    use std::thread::JoinHandle;
    use std::time::Instant;

    enum AcquireReply {
        /// Reader already committed delivery via `hooks.on_lease_granted(&grant)`.
        GrantDelivered(LeaseGrant),
        /// Grant arrived after cancel/park/stop; reader already queued `ReleaseStaleGrant`.
        GrantDiscarded,
        Denied {
            reason: String,
            retry_after_ms: Option<u64>,
        },
    }

    /// Bounded exponential backoff schedule (`200ms -> 500ms -> 1s -> 2s -> 5s` cap) used to
    /// reconnect when the external GPU arbiter restarts or drops the socket.
    const RECONNECT_BACKOFFS_MS: &[u64] = &[200, 500, 1_000, 2_000, 5_000];

    /// Reject arbiter sockets owned by untrusted UIDs (`peer_uid == my_euid || peer_uid == 0`).
    pub(super) fn validate_peer_uid(peer_uid: u32, my_euid: u32) -> io::Result<()> {
        if peer_uid == my_euid || peer_uid == 0 {
            Ok(())
        } else {
            Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "refusing GPU arbiter socket owned by untrusted uid {peer_uid} (expected {my_euid} or 0)"
                ),
            ))
        }
    }

    fn verify_peer_uid(stream: &UnixStream) -> io::Result<u32> {
        let peer = platform::handles::peer(stream).map_err(|e| {
            io::Error::new(
                e.kind(),
                format!("failed to verify GPU arbiter socket peer credentials (SO_PEERCRED): {e}"),
            )
        })?;
        let my_euid = platform::process::effective_uid();
        validate_peer_uid(peer.uid, my_euid)?;
        Ok(peer.uid)
    }

    /// `opened` gets the socket before anything is waited for, so that it can be closed meanwhile.
    fn connect_and_handshake(
        config: &ArbiterClientConfig,
        opened: impl FnOnce(&UnixStream) -> io::Result<()>,
    ) -> io::Result<(UnixStream, WelcomeInfo)> {
        let mut stream = UnixStream::connect(&config.socket_path).map_err(|e| {
            io::Error::new(
                e.kind(),
                format!(
                    "failed to connect to GPU arbiter socket {}: {e}",
                    config.socket_path.display()
                ),
            )
        })?;
        // Verify peer UID via SO_PEERCRED / getpeereid BEFORE sending Hello or trusting ParkNow.
        verify_peer_uid(&stream)?;
        opened(&stream)?;
        stream.set_read_timeout(Some(config.handshake_timeout))?;
        stream.set_write_timeout(Some(config.handshake_timeout))?;

        let hello = ClientMsg::Hello {
            protocol_version: PROTOCOL_VERSION,
            engine_version: config.engine_version.clone(),
            pid: std::process::id(),
            lease_scoped_workers: true,
            supports_expand: true,
            supports_partial_yield: true,
            supports_vram_shrink: true,
        };
        write_frame(&mut stream, &hello)?;

        let welcome_msg: ServerMsg = read_frame(&mut stream)?.ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "GPU arbiter closed connection before Welcome handshake",
            )
        })?;
        let welcome = match welcome_msg {
            ServerMsg::Welcome {
                protocol_version,
                server_version,
                heartbeat_interval_ms,
                vram_share_bytes,
                gpus,
            } => {
                if protocol_version != PROTOCOL_VERSION {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "GPU arbiter protocol_version mismatch: expected {PROTOCOL_VERSION}, got {protocol_version} (server={server_version})"
                        ),
                    ));
                }
                WelcomeInfo {
                    protocol_version,
                    server_version,
                    heartbeat_interval_ms,
                    vram_share_bytes: vram_share_bytes.filter(|&b| b > 0),
                    gpus,
                }
            }
            ServerMsg::Error { message } => {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    format!("GPU arbiter rejected handshake: {message}"),
                ));
            }
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("expected Welcome during GPU arbiter handshake, got {other:?}"),
                ));
            }
        };

        stream.set_read_timeout(None)?;
        stream.set_write_timeout(Some(DEFAULT_WRITE_TIMEOUT))?;
        Ok((stream, welcome))
    }

    struct PendingAcquire {
        cancel: CancelHandle,
        delivering: bool,
        reply: Option<AcquireReply>,
    }

    #[derive(Clone, Debug)]
    enum PendingReleaseKind {
        /// Response to full `ServerMsg::Yield` (`ClientMsg::Released`).
        Released { resumable: bool },
        /// Voluntary or upgrade `ClientMsg::Release`.
        Release,
        /// Response to per-GPU partial `ServerMsg::Yield` (`ClientMsg::PartialReleased`).
        PartialReleased {
            released_gpu_indices: Vec<u32>,
            released_gpu_uuids: Vec<String>,
        },
    }

    #[derive(Clone, Debug)]
    struct PendingLeaseRelease {
        conn_gen: u64,
        lease_id: String,
        kind: PendingReleaseKind,
    }

    struct SharedState {
        pending: BTreeMap<String, PendingAcquire>,
        stopped: bool,
        parked: Option<String>,
        park_notified: bool,
        idle_exit_deferred_until: Option<Instant>,
        disconnected: Option<String>,
        connection_gen: u64,
        /// Highest connection generation whose `OpsMsg::Disconnected` has finished draining on
        /// `arbiter-ops` (including all earlier `Yield`/`UpgradeRelease` ops for that generation).
        /// `run_reader_loop` waits for `disconnected_drained_gen >= cur_gen` before reconnecting.
        disconnected_drained_gen: u64,
        idle_wake_seq: u64,
        /// Withheld lease release awaiting exit of one or more stuck GPU worker processes.
        pending_release: Option<PendingLeaseRelease>,
    }

    enum OpsMsg {
        Yield {
            conn_gen: u64,
            lease_id: String,
            deadline_ms: u64,
            reason: String,
            gpu_indices: Vec<u32>,
            gpu_uuids: Vec<String>,
        },
        ExpandAvailable {
            conn_gen: u64,
            lease_id: String,
            gpu_indices: Vec<u32>,
            gpu_uuids: Vec<String>,
            vram_cap_bytes: u64,
        },
        ShrinkVram {
            conn_gen: u64,
            lease_id: String,
            target_vram_cap_bytes: u64,
            deadline_ms: u64,
            reason: String,
            gpu_indices: Vec<u32>,
            gpu_uuids: Vec<String>,
        },
        ExpandVram {
            conn_gen: u64,
            lease_id: String,
            new_vram_cap_bytes: u64,
            gpu_indices: Vec<u32>,
            gpu_uuids: Vec<String>,
        },
        UpgradeRelease {
            conn_gen: u64,
            lease_id: String,
        },
        CheckPendingRelease,
        ParkNow {
            reason: String,
        },
        Disconnected {
            conn_gen: u64,
            reason: String,
        },
        Reconnected,
        ReleaseStaleGrant {
            conn_gen: u64,
            lease_id: String,
        },
        Stop,
    }

    struct ClientShared {
        config: ArbiterClientConfig,
        welcome: WelcomeInfo,
        heartbeat_interval_ms: AtomicU64,
        /// Latest non-zero `Welcome.vram_share_bytes` (0 = unset).
        vram_share_bytes: AtomicU64,
        hooks: Arc<dyn ArbiterHooks>,
        /// Active write stream tagged with its `connection_gen` so stale-generation writers can
        /// never emit frames onto a reconnected socket.
        writer: Mutex<Option<(u64, UnixStream)>>,
        shutdown_handle: Mutex<Option<UnixStream>>,
        next_req_id: AtomicU64,
        state: Mutex<SharedState>,
        state_cv: Arc<Condvar>,
    }

    fn merge_partial_released_gpus(
        a_indices: Vec<u32>,
        a_uuids: Vec<String>,
        b_indices: Vec<u32>,
        b_uuids: Vec<String>,
    ) -> (Vec<u32>, Vec<String>) {
        let keep_uuids = !a_uuids.is_empty()
            && !b_uuids.is_empty()
            && a_uuids.len() == a_indices.len()
            && b_uuids.len() == b_indices.len();
        if keep_uuids {
            let mut by_idx: BTreeMap<u32, String> = BTreeMap::new();
            for (ord, uuid) in a_indices.into_iter().zip(a_uuids) {
                by_idx.insert(ord, uuid);
            }
            for (ord, uuid) in b_indices.into_iter().zip(b_uuids) {
                by_idx.insert(ord, uuid);
            }
            (by_idx.keys().copied().collect(), by_idx.into_values().collect())
        } else {
            let mut set: std::collections::BTreeSet<u32> = a_indices.into_iter().collect();
            set.extend(b_indices);
            (set.into_iter().collect(), Vec::new())
        }
    }

    impl ClientShared {
        /// Write `msg` ONLY if the live socket still belongs to `conn_gen`. Returns `Ok(true)` if
        /// written, `Ok(false)` if `conn_gen` is already disconnected/superseded, or `Err(io)` on
        /// socket write failure.
        fn send_msg_for_gen(&self, conn_gen: u64, msg: &ClientMsg) -> io::Result<bool> {
            let mut guard = self.writer.lock().unwrap_or_else(|e| e.into_inner());
            match guard.as_mut() {
                Some((writer_gen, stream)) if *writer_gen == conn_gen => {
                    write_frame(stream, msg)?;
                    Ok(true)
                }
                _ => Ok(false),
            }
        }

        fn is_gen_connected(&self, conn_gen: u64) -> bool {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            !st.stopped && st.disconnected.is_none() && st.connection_gen == conn_gen
        }

        fn shutdown_socket_now(&self) {
            if let Some(sh) = self
                .shutdown_handle
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take()
            {
                let _ = sh.shutdown(Shutdown::Both);
            }
            *self.writer.lock().unwrap_or_else(|e| e.into_inner()) = None;
        }

        fn trigger_disconnect(
            &self,
            gen: u64,
            reason: String,
            ops_tx: &mpsc::Sender<OpsMsg>,
        ) -> bool {
            let notify = {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if st.stopped
                    || st
                        .parked
                        .as_deref()
                        .is_some_and(|r| r != "idle_exit_timeout")
                    || st.connection_gen != gen
                    || st.disconnected.is_some()
                {
                    false
                } else {
                    st.disconnected = Some(reason.clone());
                    true
                }
            };
            if notify {
                // Close writer and wake any blocked `read_frame` outside `state` lock.
                self.shutdown_socket_now();
                self.state_cv.notify_all();
                let _ = ops_tx.send(OpsMsg::Disconnected {
                    conn_gen: gen,
                    reason,
                });
            }
            notify
        }

        fn is_stopped_or_final_parked(&self) -> bool {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.stopped
                || st
                    .parked
                    .as_deref()
                    .is_some_and(|r| r != "idle_exit_timeout")
        }

        /// Block until `arbiter-ops` has finished draining `OpsMsg::Disconnected` for `conn_gen`
        /// (guaranteeing all prior `Yield`/`UpgradeRelease` ops for `conn_gen` have also drained),
        /// waking immediately on stop or final park.
        fn wait_for_disconnect_drained(&self, conn_gen: u64) -> bool {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if st.stopped
                    || st
                        .parked
                        .as_deref()
                        .is_some_and(|r| r != "idle_exit_timeout")
                {
                    return false;
                }
                if st.disconnected_drained_gen >= conn_gen {
                    return true;
                }
                st = self
                    .state_cv
                    .wait(st)
                    .unwrap_or_else(|e| e.into_inner());
            }
        }

        /// Sleep up to `delay` before a reconnect attempt, waking immediately on stop or final park.
        /// Returns `true` if reconnect should proceed, `false` if client is stopping/parked.
        fn sleep_interruptible_for_reconnect(&self, delay: Duration) -> bool {
            let deadline = Instant::now() + delay;
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if st.stopped
                    || st
                        .parked
                        .as_deref()
                        .is_some_and(|r| r != "idle_exit_timeout")
                {
                    return false;
                }
                let rem = deadline.saturating_duration_since(Instant::now());
                if rem.is_zero() {
                    return true;
                }
                let (next_st, timeout) = self
                    .state_cv
                    .wait_timeout(st, rem)
                    .unwrap_or_else(|e| e.into_inner());
                st = next_st;
                if timeout.timed_out() {
                    return !st.stopped
                        && !st
                            .parked
                            .as_deref()
                            .is_some_and(|r| r != "idle_exit_timeout");
                }
            }
        }

        fn notify_park_once(self: &Arc<Self>, reason: &str) {
            let should_notify = {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if !st.park_notified {
                    st.park_notified = true;
                    true
                } else {
                    false
                }
            };
            if should_notify {
                let finish = |shared: Arc<ClientShared>, reason: &str| {
                    let proceeded = shared.hooks.on_park_now(reason);
                    if !proceeded
                        && reason == "idle_exit_timeout"
                        && shared.clear_park_if_idle_exit_aborted()
                    {
                        shared.hooks.on_idle_exit_deferred();
                    }
                };
                let shared_bg = Arc::clone(self);
                let reason_bg = reason.to_owned();
                // Spawn onto a dedicated detached thread so `arbiter-ops` / `arbiter-hb` NEVER
                // hold themselves open while `on_park_now` calls `Service::stop()` -> `client.stop()`
                // (prevents AB-BA deadlock with concurrent `Service::stop()`).
                if std::thread::Builder::new()
                    .name("arbiter-park-shutdown".into())
                    .spawn(move || finish(shared_bg, &reason_bg))
                    .is_err()
                {
                    finish(Arc::clone(self), reason);
                }
            }
        }

        fn clear_park_if_idle_exit_aborted(&self) -> bool {
            let cleared = {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if st.parked.as_deref() == Some("idle_exit_timeout") {
                    st.parked = None;
                    st.park_notified = false;
                    st.idle_exit_deferred_until = self
                        .config
                        .idle_exit
                        .map(|d| Instant::now() + d.max(Duration::from_millis(50)));
                    true
                } else {
                    false
                }
            };
            if cleared {
                self.state_cv.notify_all();
            }
            cleared
        }

        fn mark_parked(&self, reason: String) -> bool {
            let newly_parked = {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if st.parked.is_none() {
                    st.parked = Some(reason);
                    true
                } else if st.parked.as_deref() == Some("idle_exit_timeout")
                    && reason != "idle_exit_timeout"
                {
                    // Explicit server `ParkNow` supersedes an in-progress idle-exit check so
                    // deferring idle-exit can never swallow a real server park request.
                    st.parked = Some(reason);
                    st.park_notified = false;
                    true
                } else {
                    false
                }
            };
            self.state_cv.notify_all();
            newly_parked
        }

        fn is_stopped_or_parked(&self) -> bool {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.stopped || st.parked.is_some()
        }

        fn set_pending_release(&self, pending: PendingLeaseRelease) {
            {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if !st.stopped
                    && st.disconnected.is_none()
                    && st.connection_gen == pending.conn_gen
                {
                    let next = match (st.pending_release.take(), pending) {
                        (
                            Some(PendingLeaseRelease {
                                conn_gen: prev_gen,
                                lease_id: prev_id,
                                kind:
                                    PendingReleaseKind::PartialReleased {
                                        released_gpu_indices: prev_idx,
                                        released_gpu_uuids: prev_uuids,
                                    },
                            }),
                            PendingLeaseRelease {
                                conn_gen,
                                lease_id,
                                kind:
                                    PendingReleaseKind::PartialReleased {
                                        released_gpu_indices: new_idx,
                                        released_gpu_uuids: new_uuids,
                                    },
                            },
                        ) if prev_gen == conn_gen && prev_id == lease_id => {
                            let (released_gpu_indices, released_gpu_uuids) =
                                merge_partial_released_gpus(prev_idx, prev_uuids, new_idx, new_uuids);
                            PendingLeaseRelease {
                                conn_gen,
                                lease_id,
                                kind: PendingReleaseKind::PartialReleased {
                                    released_gpu_indices,
                                    released_gpu_uuids,
                                },
                            }
                        }
                        (_, new_pending) => new_pending,
                    };
                    st.pending_release = Some(next);
                    st.idle_wake_seq = st.idle_wake_seq.saturating_add(1);
                }
            }
            self.state_cv.notify_all();
        }

        fn take_pending_partial_release_for(
            &self,
            conn_gen: u64,
            lease_id: &str,
        ) -> Option<(Vec<u32>, Vec<String>)> {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let matches = matches!(
                st.pending_release.as_ref(),
                Some(PendingLeaseRelease {
                    conn_gen: g,
                    lease_id: id,
                    kind: PendingReleaseKind::PartialReleased { .. },
                }) if *g == conn_gen && id == lease_id
            );
            if !matches {
                return None;
            }
            match st.pending_release.take() {
                Some(PendingLeaseRelease {
                    kind:
                        PendingReleaseKind::PartialReleased {
                            released_gpu_indices,
                            released_gpu_uuids,
                        },
                    ..
                }) => Some((released_gpu_indices, released_gpu_uuids)),
                _ => None,
            }
        }

        fn clear_pending_release_for(&self, conn_gen: u64, lease_id: &str) {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st
                .pending_release
                .as_ref()
                .is_some_and(|p| p.conn_gen == conn_gen && p.lease_id == lease_id)
            {
                st.pending_release = None;
            }
        }

        fn perform_park_drain_and_notify(self: &Arc<Self>, reason: &str) {
            let conn_gen = self
                .state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .connection_gen;
            let status = self.hooks.runtime_status();
            if let Some(lease_id) = status.active_lease_id {
                let outcome = self.hooks.on_yield(&lease_id, DEFAULT_PARK_DRAIN_MS, reason);
                if outcome.active_matched && outcome.all_workers_exited {
                    self.clear_pending_release_for(conn_gen, &lease_id);
                    if matches!(
                        self.send_msg_for_gen(
                            conn_gen,
                            &ClientMsg::Release {
                                lease_id,
                                vram_bytes_remaining: outcome.vram_bytes_remaining,
                            },
                        ),
                        Ok(true)
                    ) {
                        self.hooks.after_lease_released();
                    }
                } else if outcome.active_matched {
                    self.set_pending_release(PendingLeaseRelease {
                        conn_gen,
                        lease_id,
                        kind: PendingReleaseKind::Release,
                    });
                }
            } else if let Some(outcome) = self.hooks.on_idle_vram_release_outcome() {
                if let Some(lease_id) = outcome.lease_id {
                    if outcome.all_workers_exited {
                        self.clear_pending_release_for(conn_gen, &lease_id);
                        if matches!(
                            self.send_msg_for_gen(
                                conn_gen,
                                &ClientMsg::Release {
                                    lease_id,
                                    vram_bytes_remaining: outcome.vram_bytes_remaining,
                                },
                            ),
                            Ok(true)
                        ) {
                            self.hooks.after_lease_released();
                        }
                    } else {
                        self.set_pending_release(PendingLeaseRelease {
                            conn_gen,
                            lease_id,
                            kind: PendingReleaseKind::Release,
                        });
                    }
                }
            }
            self.notify_park_once(reason);
        }
    }

    /// Perform a standalone `Hello` / `Welcome` handshake against the arbiter socket to inspect
    /// `WelcomeInfo` (e.g. advertised `gpus` and `vram_share_bytes`) before booting the GPU pool.
    pub fn probe_welcome(config: &ArbiterClientConfig) -> io::Result<WelcomeInfo> {
        let (_stream, welcome) = connect_and_handshake(config, |_| Ok(()))?;
        Ok(welcome)
    }

    /// Live `cozy-arbiter/1` Unix-socket client.
    pub struct ArbiterClient {
        shared: Arc<ClientShared>,
        ops_tx: mpsc::Sender<OpsMsg>,
        threads: Mutex<Vec<JoinHandle<()>>>,
    }

    impl ArbiterClient {
        /// Connect to the external GPU arbiter socket, perform the `Hello` / `Welcome` handshake
        /// (validating `protocol_version == 1`), and start background reader, ops, and heartbeat
        /// threads.
        pub fn connect(
            config: ArbiterClientConfig,
            hooks: Arc<dyn ArbiterHooks>,
        ) -> io::Result<Arc<Self>> {
            let (stream, welcome) = connect_and_handshake(&config, |_| Ok(()))?;
            let write_stream = stream.try_clone()?;
            let shutdown_handle = stream.try_clone()?;
            let initial_hb_ms = welcome.heartbeat_interval_ms;
            let initial_vram_share = welcome.vram_share_bytes.unwrap_or(0);

            let shared = Arc::new(ClientShared {
                config,
                welcome,
                heartbeat_interval_ms: AtomicU64::new(initial_hb_ms),
                vram_share_bytes: AtomicU64::new(initial_vram_share),
                hooks,
                writer: Mutex::new(Some((1, write_stream))),
                shutdown_handle: Mutex::new(Some(shutdown_handle)),
                next_req_id: AtomicU64::new(1),
                state: Mutex::new(SharedState {
                    pending: BTreeMap::new(),
                    stopped: false,
                    parked: None,
                    park_notified: false,
                    idle_exit_deferred_until: None,
                    disconnected: None,
                    connection_gen: 1,
                    disconnected_drained_gen: 0,
                    idle_wake_seq: 0,
                    pending_release: None,
                }),
                state_cv: Arc::new(Condvar::new()),
            });

            let (ops_tx, ops_rx) = mpsc::channel::<OpsMsg>();
            let mut threads = Vec::with_capacity(3);

            {
                let shared_ops = Arc::clone(&shared);
                let ops_tx_ops = ops_tx.clone();
                threads.push(
                    std::thread::Builder::new()
                        .name("arbiter-ops".into())
                        .spawn(move || run_ops_loop(shared_ops, ops_rx, ops_tx_ops))?,
                );
            }
            {
                let shared_rx = Arc::clone(&shared);
                let ops_tx_rx = ops_tx.clone();
                threads.push(
                    std::thread::Builder::new()
                        .name("arbiter-rx".into())
                        .spawn(move || run_reader_loop(shared_rx, stream, ops_tx_rx))?,
                );
            }
            {
                let shared_hb = Arc::clone(&shared);
                let ops_tx_hb = ops_tx.clone();
                threads.push(
                    std::thread::Builder::new()
                        .name("arbiter-hb".into())
                        .spawn(move || run_heartbeat_loop(shared_hb, ops_tx_hb))?,
                );
            }

            Ok(Arc::new(Self {
                shared,
                ops_tx,
                threads: Mutex::new(threads),
            }))
        }

        pub fn welcome(&self) -> &WelcomeInfo {
            &self.shared.welcome
        }

        /// Latest per-GPU VRAM share (bytes) advertised in `ServerMsg::Welcome.vram_share_bytes`,
        /// refreshed across reconnects (`None` when omitted by the arbiter).
        pub fn vram_share_bytes(&self) -> Option<u64> {
            let bytes = self.shared.vram_share_bytes.load(Ordering::Acquire);
            (bytes > 0).then_some(bytes)
        }

        pub fn is_parked(&self) -> bool {
            self.shared
                .state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .parked
                .is_some()
        }

        pub fn is_disconnected(&self) -> bool {
            self.shared
                .state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .disconnected
                .is_some()
        }

        /// Request serialized off-reactor release of an idle but insufficient lease (e.g. a waiting
        /// multi-GPU or larger-VRAM job cannot fit in the currently held lease) so the scheduler
        /// can immediately re-acquire a properly sized lease (`P1-9`).
        pub fn request_lease_upgrade(&self, lease_id: String) {
            let conn_gen = {
                let st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
                if st.stopped || st.disconnected.is_some() {
                    return;
                }
                st.connection_gen
            };
            let _ = self
                .ops_tx
                .send(OpsMsg::UpgradeRelease { conn_gen, lease_id });
        }

        /// Wake the heartbeat / idle-release loop immediately (e.g. when the last GPU run ends).
        pub fn notify_idle_changed(&self) {
            {
                let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
                st.idle_wake_seq = st.idle_wake_seq.saturating_add(1);
            }
            self.shared.state_cv.notify_all();
        }

        /// Send cooperative [`ClientMsg::VramShrunk`] fenced by `conn_gen`.
        /// Returns `true` if written on the live socket matching `conn_gen`.
        pub fn send_vram_shrunk(
            &self,
            conn_gen: u64,
            lease_id: String,
            vram_cap_bytes: u64,
            gpu_indices: Vec<u32>,
            gpu_uuids: Vec<String>,
        ) -> bool {
            if !self.shared.is_gen_connected(conn_gen) {
                return false;
            }
            match self.shared.send_msg_for_gen(
                conn_gen,
                &ClientMsg::VramShrunk {
                    lease_id: lease_id.clone(),
                    vram_cap_bytes,
                    gpu_indices,
                    gpu_uuids,
                },
            ) {
                Ok(sent) => sent,
                Err(err) => {
                    tracing::warn!(
                        target: crate::config::MACHINE,
                        lease_id = %lease_id,
                        error = %err,
                        "failed to send VramShrunk to external GPU arbiter"
                    );
                    self.shared.trigger_disconnect(
                        conn_gen,
                        format!("external GPU arbiter VramShrunk send failed: {err}"),
                        &self.ops_tx,
                    );
                    false
                }
            }
        }

        /// Acquire a GPU lease from the external arbiter with bounded `Denied { retry_after_ms }`
        /// backoff and immediate wakeable cancellation.
        pub fn acquire_lease(
            &self,
            req: LeaseRequest,
            cancel: &CancelHandle,
        ) -> Result<LeaseGrant, ArbiterError> {
            cancel.register_waker(Arc::clone(&self.shared.state_cv));
            let mut exp_backoff = self.shared.config.base_backoff.max(Duration::from_millis(1));
            let max_backoff = self.shared.config.max_backoff.max(exp_backoff);
            let mut denied_attempts = 0u32;

            loop {
                if cancel.is_canceled() {
                    return Err(ArbiterError::Canceled);
                }
                let seq = self.shared.next_req_id.fetch_add(1, Ordering::Relaxed);
                let request_id = format!("req-{seq}");
                let conn_gen = {
                    let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
                    if st.stopped {
                        return Err(ArbiterError::Canceled);
                    }
                    if let Some(reason) = &st.parked {
                        return Err(ArbiterError::Parked {
                            reason: reason.clone(),
                        });
                    }
                    if let Some(reason) = &st.disconnected {
                        return Err(ArbiterError::Io(io::Error::new(
                            io::ErrorKind::BrokenPipe,
                            reason.clone(),
                        )));
                    }
                    st.pending.insert(
                        request_id.clone(),
                        PendingAcquire {
                            cancel: cancel.clone(),
                            delivering: false,
                            reply: None,
                        },
                    );
                    st.connection_gen
                };

                let max_gpus = req.gpu_count.max(1);
                let ideal_gpus = req.ideal_gpus.map(|i| i.max(1));
                let min_gpus = req.min_gpus.map(|m| m.clamp(1, ideal_gpus.unwrap_or(max_gpus)));
                let (min_gpus, ideal_gpus) = match (min_gpus, ideal_gpus) {
                    (Some(min), Some(ideal)) => (Some(min), Some(ideal.max(min))),
                    (Some(min), None) => (Some(min), Some(max_gpus)),
                    (None, Some(ideal)) => (None, Some(ideal)),
                    (None, None) => (None, None),
                };
                tracing::info!(
                    target: crate::config::MACHINE,
                    request_id = %request_id,
                    min_vram_mib = req.min_vram_bytes / (1 << 20),
                    ideal_vram_mib = req.ideal_vram_bytes / (1 << 20),
                    gpu_count = max_gpus,
                    min_gpus = ?min_gpus,
                    ideal_gpus = ?ideal_gpus,
                    priority = ?req.priority,
                    "waiting for external GPU arbiter lease grant"
                );
                let msg = ClientMsg::AcquireLease {
                    request_id: request_id.clone(),
                    min_vram_bytes: req.min_vram_bytes,
                    ideal_vram_bytes: req.ideal_vram_bytes,
                    gpu_count: max_gpus,
                    min_gpus,
                    ideal_gpus,
                    priority: req.priority,
                };
                match self.shared.send_msg_for_gen(conn_gen, &msg) {
                    Ok(true) => {}
                    Ok(false) => {
                        self.shared
                            .state
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .pending
                            .remove(&request_id);
                        return Err(ArbiterError::Io(io::Error::new(
                            io::ErrorKind::BrokenPipe,
                            "external GPU arbiter socket disconnected (reconnecting)",
                        )));
                    }
                    Err(err) => {
                        self.shared
                            .state
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .pending
                            .remove(&request_id);
                        self.shared.trigger_disconnect(
                            conn_gen,
                            format!("external GPU arbiter AcquireLease send failed: {err}"),
                            &self.ops_tx,
                        );
                        return Err(ArbiterError::Io(err));
                    }
                }

                let reply = {
                    let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
                    loop {
                        let delivering = if let Some(entry) = st.pending.get_mut(&request_id) {
                            if let Some(reply) = entry.reply.take() {
                                st.pending.remove(&request_id);
                                break Ok(reply);
                            }
                            entry.delivering
                        } else {
                            break Err(ArbiterError::Canceled);
                        };
                        // While `run_reader_loop` is executing `hooks.on_lease_granted(&grant)`,
                        // keep waiting even if cancel/stopped/parked flips so `ExternalLeaseGranted`
                        // strictly happens-before `acquire_lease` returns `Ok(grant)` (`P1-1`).
                        if !delivering {
                            if cancel.is_canceled() || st.stopped {
                                st.pending.remove(&request_id);
                                break Err(ArbiterError::Canceled);
                            }
                            if let Some(reason) = st.parked.clone() {
                                st.pending.remove(&request_id);
                                break Err(ArbiterError::Parked { reason });
                            }
                            if let Some(reason) = st.disconnected.clone() {
                                st.pending.remove(&request_id);
                                break Err(ArbiterError::Io(io::Error::new(
                                    io::ErrorKind::BrokenPipe,
                                    reason,
                                )));
                            }
                            if st.connection_gen != conn_gen {
                                st.pending.remove(&request_id);
                                break Err(ArbiterError::Io(io::Error::new(
                                    io::ErrorKind::BrokenPipe,
                                    "external GPU arbiter connection generation changed",
                                )));
                            }
                        }
                        st = self
                            .shared
                            .state_cv
                            .wait(st)
                            .unwrap_or_else(|e| e.into_inner());
                    }
                }?;

                match reply {
                    AcquireReply::GrantDelivered(grant) => {
                        // Reader atomically committed delivery to `hooks.on_lease_granted(&grant)`
                        // while uncanceled/unparked; NEVER send a conflicting duplicate `Release` here.
                        return Ok(grant);
                    }
                    AcquireReply::GrantDiscarded => {
                        if let Some(reason) = self
                            .shared
                            .state
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .parked
                            .clone()
                        {
                            return Err(ArbiterError::Parked { reason });
                        }
                        return Err(ArbiterError::Canceled);
                    }
                    AcquireReply::Denied {
                        reason,
                        retry_after_ms,
                    } => {
                        let Some(retry_ms) = retry_after_ms else {
                            return Err(ArbiterError::Denied { reason });
                        };
                        denied_attempts = denied_attempts.saturating_add(1);
                        let delay = if retry_ms == 0 {
                            let d = exp_backoff;
                            exp_backoff = exp_backoff.saturating_mul(2).min(max_backoff);
                            d
                        } else {
                            Duration::from_millis(retry_ms).min(max_backoff)
                        };
                        tracing::info!(
                            target: crate::config::MACHINE,
                            request_id = %request_id,
                            attempt = denied_attempts,
                            delay_ms = delay.as_millis() as u64,
                            reason = %reason,
                            "waiting for external GPU arbiter lease grant (not now; asking again)"
                        );
                        let deadline = Instant::now() + delay;
                        let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
                        while Instant::now() < deadline {
                            if cancel.is_canceled() || st.stopped {
                                return Err(ArbiterError::Canceled);
                            }
                            if let Some(park_reason) = st.parked.clone() {
                                return Err(ArbiterError::Parked {
                                    reason: park_reason,
                                });
                            }
                            if let Some(disc) = st.disconnected.clone() {
                                return Err(ArbiterError::Io(io::Error::new(
                                    io::ErrorKind::BrokenPipe,
                                    disc,
                                )));
                            }
                            let rem = deadline.saturating_duration_since(Instant::now());
                            let (next_st, timeout) = self
                                .shared
                                .state_cv
                                .wait_timeout(st, rem)
                                .unwrap_or_else(|e| e.into_inner());
                            st = next_st;
                            if timeout.timed_out() {
                                break;
                            }
                        }
                    }
                }
            }
        }

        /// Signal background threads to stop and close the socket WITHOUT joining yet.
        /// Used by `NodeScheduler::stop` so the scheduler reactor can shut down and wake any
        /// in-flight `handle_external_yield` before joining `arbiter-ops`.
        pub fn signal_stop(&self) {
            let newly_stopped = {
                let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
                if st.stopped {
                    false
                } else {
                    st.stopped = true;
                    true
                }
            };
            if newly_stopped {
                self.shared.state_cv.notify_all();
                let _ = self.ops_tx.send(OpsMsg::Stop);
                self.shared.shutdown_socket_now();
            }
        }

        /// Stop background threads and close the arbiter Unix socket cleanly.
        pub fn stop(&self) {
            self.signal_stop();

            let handles = std::mem::take(
                &mut *self.threads.lock().unwrap_or_else(|e| e.into_inner()),
            );
            let cur = std::thread::current().id();
            for handle in handles {
                if handle.thread().id() != cur {
                    let _ = handle.join();
                }
            }
        }
    }

    impl Drop for ArbiterClient {
        fn drop(&mut self) {
            self.stop();
        }
    }

    fn run_reader_loop(
        shared: Arc<ClientShared>,
        initial_stream: UnixStream,
        ops_tx: mpsc::Sender<OpsMsg>,
    ) {
        let mut active_stream = Some(initial_stream);
        let mut cur_gen = 1u64;

        loop {
            if let Some(mut stream) = active_stream.take() {
                loop {
                    match read_frame::<_, ServerMsg>(&mut stream) {
                        Ok(Some(msg)) => match msg {
                            ServerMsg::Grant {
                                request_id,
                                lease_id,
                                gpu_indices,
                                vram_cap_bytes,
                                time_slice_ms,
                            } => {
                                if gpu_indices.is_empty() || vram_cap_bytes == 0 {
                                    let detail = format!(
                                        "malformed Grant for request {request_id} (lease {lease_id}): gpu_indices={gpu_indices:?}, vram_cap_bytes={vram_cap_bytes}"
                                    );
                                    tracing::error!(target: crate::config::MACHINE, "{detail}");
                                    {
                                        let mut st =
                                            shared.state.lock().unwrap_or_else(|e| e.into_inner());
                                        if let Some(entry) = st.pending.get_mut(&request_id) {
                                            entry.reply = Some(AcquireReply::Denied { reason: detail, retry_after_ms: Some(0) });
                                        }
                                    }
                                    if !lease_id.is_empty() {
                                        let _ = ops_tx.send(OpsMsg::ReleaseStaleGrant {
                                            conn_gen: cur_gen,
                                            lease_id,
                                        });
                                    }
                                    shared.state_cv.notify_all();
                                    continue;
                                }
                                let grant = LeaseGrant {
                                    lease_id: lease_id.clone(),
                                    gpu_indices,
                                    vram_cap_bytes,
                                    time_slice_ms,
                                };
                                let deliver = {
                                    let mut st =
                                        shared.state.lock().unwrap_or_else(|e| e.into_inner());
                                    let active = !st.stopped && st.parked.is_none();
                                    match st.pending.get_mut(&request_id) {
                                        Some(entry) if active && !entry.cancel.is_canceled() => {
                                            // Mark `delivering = true` before dropping `st` so `acquire_lease`
                                            // cannot wake/cancel until `on_lease_granted(&grant)` returns (`P1-1`).
                                            entry.delivering = true;
                                            true
                                        }
                                        Some(entry) => {
                                            entry.reply = Some(AcquireReply::GrantDiscarded);
                                            false
                                        }
                                        None => false,
                                    }
                                };
                                if deliver {
                                    // Delivered synchronously BEFORE publishing `GrantDelivered` AND BEFORE
                                    // reading the next frame so neither `ExternalLeaseAcquireDone` nor a
                                    // subsequent `Yield` can ever overtake `ExternalLeaseGranted`!
                                    shared.hooks.on_lease_granted(&grant);
                                    {
                                        let mut st =
                                            shared.state.lock().unwrap_or_else(|e| e.into_inner());
                                        if let Some(entry) = st.pending.get_mut(&request_id) {
                                            entry.delivering = false;
                                            entry.reply = Some(AcquireReply::GrantDelivered(grant));
                                        }
                                    }
                                } else {
                                    let _ = ops_tx.send(OpsMsg::ReleaseStaleGrant {
                                        conn_gen: cur_gen,
                                        lease_id,
                                    });
                                }
                                shared.state_cv.notify_all();
                            }
                            ServerMsg::Denied {
                                request_id,
                                reason,
                                retry_after_ms,
                            } => {
                                {
                                    let mut st =
                                        shared.state.lock().unwrap_or_else(|e| e.into_inner());
                                    if let Some(entry) = st.pending.get_mut(&request_id) {
                                        entry.reply = Some(AcquireReply::Denied {
                                            reason,
                                            retry_after_ms,
                                        });
                                    }
                                }
                                shared.state_cv.notify_all();
                            }
                            ServerMsg::Yield {
                                lease_id,
                                deadline_ms,
                                reason,
                                gpu_indices,
                                gpu_uuids,
                            } => {
                                let _ = ops_tx.send(OpsMsg::Yield {
                                    conn_gen: cur_gen,
                                    lease_id,
                                    deadline_ms,
                                    reason,
                                    gpu_indices,
                                    gpu_uuids,
                                });
                            }
                            ServerMsg::ExpandAvailable {
                                lease_id,
                                gpu_uuids,
                                gpu_indices,
                                vram_cap_bytes,
                            } => {
                                let _ = ops_tx.send(OpsMsg::ExpandAvailable {
                                    conn_gen: cur_gen,
                                    lease_id,
                                    gpu_indices,
                                    gpu_uuids,
                                    vram_cap_bytes,
                                });
                            }
                            ServerMsg::ShrinkVram {
                                lease_id,
                                target_vram_cap_bytes,
                                deadline_ms,
                                reason,
                                gpu_indices,
                                gpu_uuids,
                            } => {
                                let _ = ops_tx.send(OpsMsg::ShrinkVram {
                                    conn_gen: cur_gen,
                                    lease_id,
                                    target_vram_cap_bytes,
                                    deadline_ms,
                                    reason,
                                    gpu_indices,
                                    gpu_uuids,
                                });
                            }
                            ServerMsg::ExpandVram {
                                lease_id,
                                new_vram_cap_bytes,
                                gpu_indices,
                                gpu_uuids,
                            } => {
                                let _ = ops_tx.send(OpsMsg::ExpandVram {
                                    conn_gen: cur_gen,
                                    lease_id,
                                    new_vram_cap_bytes,
                                    gpu_indices,
                                    gpu_uuids,
                                });
                            }
                            ServerMsg::ParkNow { reason } => {
                                tracing::info!(
                                    target: crate::config::MACHINE,
                                    reason = %reason,
                                    "external GPU arbiter sent ParkNow"
                                );
                                if shared.mark_parked(reason.clone()) {
                                    let _ = ops_tx.send(OpsMsg::ParkNow { reason });
                                }
                            }
                            ServerMsg::Error { message } => {
                                tracing::warn!(
                                    target: crate::config::MACHINE,
                                    message = %message,
                                    "external GPU arbiter reported error"
                                );
                                {
                                    let mut st =
                                        shared.state.lock().unwrap_or_else(|e| e.into_inner());
                                    // It names no request, so it may be about something else. Only a denial ends a run: ask again, less
                                    // and less often.
                                    for entry in st.pending.values_mut().filter(|entry| entry.reply.is_none() && !entry.delivering) {
                                        entry.reply = Some(AcquireReply::Denied { reason: message.clone(), retry_after_ms: Some(0) });
                                    }
                                }
                                shared.state_cv.notify_all();
                            }
                            ServerMsg::Welcome { .. } => {
                                tracing::warn!(
                                    target: crate::config::MACHINE,
                                    "unexpected duplicate Welcome from external GPU arbiter"
                                );
                            }
                            ServerMsg::Unknown => {
                                tracing::debug!(
                                    target: crate::config::MACHINE,
                                    "ignoring unrecognized message type from external GPU arbiter"
                                );
                            }
                        },
                        Ok(None) => {
                            let reason = "external GPU arbiter closed connection (EOF)".to_owned();
                            shared.trigger_disconnect(cur_gen, reason, &ops_tx);
                            break;
                        }
                        Err(err) => {
                            let reason = format!("external GPU arbiter read error: {err}");
                            if !shared.is_stopped_or_parked() {
                                tracing::warn!(
                                    target: crate::config::MACHINE,
                                    error = %err,
                                    "external GPU arbiter read error"
                                );
                            }
                            shared.trigger_disconnect(cur_gen, reason, &ops_tx);
                            break;
                        }
                    }
                }
            }

            // Wait for `arbiter-ops` to finish draining `cur_gen` (including any slow `Yield`
            // and `OpsMsg::Disconnected { conn_gen: cur_gen }`) BEFORE reconnecting `cur_gen + 1`
            // so a prior generation can never leak frames onto or revoke a new generation's lease.
            if !shared.wait_for_disconnect_drained(cur_gen) {
                break;
            }

            // Bounded exponential backoff reconnect loop: 200ms -> 500ms -> 1s -> 2s -> 5s cap.
            let mut attempt = 0usize;
            loop {
                let backoff = Duration::from_millis(
                    RECONNECT_BACKOFFS_MS[attempt.min(RECONNECT_BACKOFFS_MS.len() - 1)],
                );
                attempt = attempt.saturating_add(1);
                if !shared.sleep_interruptible_for_reconnect(backoff) {
                    return;
                }
                let opened = |stream: &UnixStream| {
                    *shared.shutdown_handle.lock().unwrap_or_else(|e| e.into_inner()) = Some(stream.try_clone()?);
                    // Stop closes what stands there after it has said so.
                    if shared.is_stopped_or_final_parked() { Err(io::ErrorKind::Interrupted.into()) } else { Ok(()) }
                };
                match connect_and_handshake(&shared.config, opened) {
                    Ok((new_stream, new_welcome)) => {
                        let write_stream =
                            match new_stream.try_clone() {
                                Ok(stream) => stream,
                                Err(err) => {
                                    tracing::warn!(
                                        target: crate::config::MACHINE,
                                        error = %err,
                                        "failed to clone reconnected GPU arbiter stream; retrying"
                                    );
                                    continue;
                                }
                            };
                        let next_gen = cur_gen.saturating_add(1);
                        shared
                            .heartbeat_interval_ms
                            .store(new_welcome.heartbeat_interval_ms, Ordering::Release);
                        shared
                            .vram_share_bytes
                            .store(new_welcome.vram_share_bytes.unwrap_or(0), Ordering::Release);
                        *shared.writer.lock().unwrap_or_else(|e| e.into_inner()) =
                            Some((next_gen, write_stream));
                        cur_gen = {
                            let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
                            if st.stopped
                                || st
                                    .parked
                                    .as_deref()
                                    .is_some_and(|r| r != "idle_exit_timeout")
                            {
                                drop(st);
                                shared.shutdown_socket_now();
                                return;
                            }
                            st.connection_gen = next_gen;
                            st.disconnected = None;
                            next_gen
                        };
                        shared.state_cv.notify_all();
                        tracing::info!(
                            target: crate::config::MACHINE,
                            socket = %shared.config.socket_path.display(),
                            server = %new_welcome.server_version,
                            heartbeat_ms = new_welcome.heartbeat_interval_ms,
                            generation = cur_gen,
                            "reconnected to external GPU lease arbiter"
                        );
                        let _ = ops_tx.send(OpsMsg::Reconnected);
                        active_stream = Some(new_stream);
                        break;
                    }
                    Err(err) => {
                        tracing::warn!(
                            target: crate::config::MACHINE,
                            socket = %shared.config.socket_path.display(),
                            attempt,
                            next_backoff_ms =
                                RECONNECT_BACKOFFS_MS[attempt.min(RECONNECT_BACKOFFS_MS.len() - 1)],
                            error = %err,
                            "external GPU arbiter reconnect failed; retrying"
                        );
                    }
                }
            }
        }
    }

    fn run_ops_loop(
        shared: Arc<ClientShared>,
        ops_rx: mpsc::Receiver<OpsMsg>,
        ops_tx: mpsc::Sender<OpsMsg>,
    ) {
        while let Ok(msg) = ops_rx.recv() {
            match msg {
                OpsMsg::Yield {
                    conn_gen,
                    lease_id,
                    deadline_ms,
                    reason,
                    gpu_indices,
                    gpu_uuids,
                } => {
                    if shared
                        .state
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .stopped
                    {
                        break;
                    }
                    if !shared.is_gen_connected(conn_gen) {
                        continue;
                    }
                    if gpu_indices.is_empty() && gpu_uuids.is_empty() {
                        let outcome = shared.hooks.on_yield(&lease_id, deadline_ms, &reason);
                        if outcome.active_matched && shared.is_gen_connected(conn_gen) {
                            if outcome.all_workers_exited {
                                shared.clear_pending_release_for(conn_gen, &lease_id);
                                match shared.send_msg_for_gen(
                                    conn_gen,
                                    &ClientMsg::Released {
                                        lease_id: lease_id.clone(),
                                        resumable: outcome.resumable,
                                        vram_bytes_remaining: outcome.vram_bytes_remaining,
                                    },
                                ) {
                                    Ok(true) => {
                                        // Notify only when this yield matched and completed on the
                                        // same live connection generation.
                                        shared.hooks.after_lease_released();
                                    }
                                    Ok(false) => {}
                                    Err(err) => {
                                        tracing::warn!(
                                            target: crate::config::MACHINE,
                                            lease_id = %lease_id,
                                            error = %err,
                                            "failed to send Released to external GPU arbiter"
                                        );
                                        shared.trigger_disconnect(
                                            conn_gen,
                                            format!("external GPU arbiter Released send failed: {err}"),
                                            &ops_tx,
                                        );
                                    }
                                }
                            } else {
                                shared.set_pending_release(PendingLeaseRelease {
                                    conn_gen,
                                    lease_id,
                                    kind: PendingReleaseKind::Released {
                                        resumable: outcome.resumable,
                                    },
                                });
                            }
                        }
                    } else {
                        let outcome = shared.hooks.on_partial_yield(
                            &lease_id,
                            deadline_ms,
                            &reason,
                            &gpu_indices,
                            &gpu_uuids,
                        );
                        if outcome.active_matched && shared.is_gen_connected(conn_gen) {
                            if outcome.full_release {
                                if outcome.all_workers_exited {
                                    shared.clear_pending_release_for(conn_gen, &lease_id);
                                    match shared.send_msg_for_gen(
                                        conn_gen,
                                        &ClientMsg::Released {
                                            lease_id: lease_id.clone(),
                                            resumable: outcome.resumable,
                                            vram_bytes_remaining: outcome.vram_bytes_remaining,
                                        },
                                    ) {
                                        Ok(true) => shared.hooks.after_lease_released(),
                                        Ok(false) => {}
                                        Err(err) => {
                                            tracing::warn!(
                                                target: crate::config::MACHINE,
                                                lease_id = %lease_id,
                                                error = %err,
                                                "failed to send fallback Released to external GPU arbiter"
                                            );
                                            shared.trigger_disconnect(
                                                conn_gen,
                                                format!(
                                                    "external GPU arbiter fallback Released send failed: {err}"
                                                ),
                                                &ops_tx,
                                            );
                                        }
                                    }
                                } else {
                                    shared.set_pending_release(PendingLeaseRelease {
                                        conn_gen,
                                        lease_id,
                                        kind: PendingReleaseKind::Released {
                                            resumable: outcome.resumable,
                                        },
                                    });
                                }
                            } else if !outcome.released_gpu_indices.is_empty()
                                || !outcome.released_gpu_uuids.is_empty()
                            {
                                if outcome.all_workers_exited {
                                    let to_send = if let Some((prev_indices, prev_uuids)) =
                                        shared.take_pending_partial_release_for(conn_gen, &lease_id)
                                    {
                                        match shared.hooks.try_complete_pending_partial_release(
                                            &lease_id,
                                            &prev_indices,
                                        ) {
                                            PendingReleaseCompletion::Ready {
                                                vram_bytes_remaining: prev_vram,
                                            } => {
                                                let (merged_idx, merged_uuids) =
                                                    merge_partial_released_gpus(
                                                        prev_indices,
                                                        prev_uuids,
                                                        outcome.released_gpu_indices,
                                                        outcome.released_gpu_uuids,
                                                    );
                                                Some((
                                                    merged_idx,
                                                    merged_uuids,
                                                    outcome
                                                        .vram_bytes_remaining
                                                        .saturating_add(prev_vram),
                                                ))
                                            }
                                            PendingReleaseCompletion::StillBlocked => {
                                                let (merged_idx, merged_uuids) =
                                                    merge_partial_released_gpus(
                                                        prev_indices,
                                                        prev_uuids,
                                                        outcome.released_gpu_indices,
                                                        outcome.released_gpu_uuids,
                                                    );
                                                shared.set_pending_release(PendingLeaseRelease {
                                                    conn_gen,
                                                    lease_id: lease_id.clone(),
                                                    kind: PendingReleaseKind::PartialReleased {
                                                        released_gpu_indices: merged_idx,
                                                        released_gpu_uuids: merged_uuids,
                                                    },
                                                });
                                                None
                                            }
                                            PendingReleaseCompletion::Superseded => None,
                                        }
                                    } else {
                                        Some((
                                            outcome.released_gpu_indices,
                                            outcome.released_gpu_uuids,
                                            outcome.vram_bytes_remaining,
                                        ))
                                    };
                                    if let Some((final_indices, final_uuids, final_vram)) = to_send
                                    {
                                        match shared.send_msg_for_gen(
                                            conn_gen,
                                            &ClientMsg::PartialReleased {
                                                lease_id: lease_id.clone(),
                                                released_gpu_uuids: final_uuids,
                                                released_gpu_indices: final_indices,
                                                vram_bytes_remaining: final_vram,
                                            },
                                        ) {
                                            Ok(true) => shared.hooks.after_partial_yield_released(),
                                            Ok(false) => {}
                                            Err(err) => {
                                                tracing::warn!(
                                                    target: crate::config::MACHINE,
                                                    lease_id = %lease_id,
                                                    error = %err,
                                                    "failed to send PartialReleased to external GPU arbiter"
                                                );
                                                shared.trigger_disconnect(
                                                    conn_gen,
                                                    format!(
                                                        "external GPU arbiter PartialReleased send failed: {err}"
                                                    ),
                                                    &ops_tx,
                                                );
                                            }
                                        }
                                    }
                                } else {
                                    shared.set_pending_release(PendingLeaseRelease {
                                        conn_gen,
                                        lease_id,
                                        kind: PendingReleaseKind::PartialReleased {
                                            released_gpu_indices: outcome.released_gpu_indices,
                                            released_gpu_uuids: outcome.released_gpu_uuids,
                                        },
                                    });
                                }
                            }
                        }
                    }
                }
                OpsMsg::ExpandAvailable {
                    conn_gen,
                    lease_id,
                    gpu_indices,
                    gpu_uuids,
                    vram_cap_bytes,
                } => {
                    if !shared.is_stopped_or_parked() && shared.is_gen_connected(conn_gen) {
                        shared.hooks.on_expand_available(
                            &lease_id,
                            &gpu_indices,
                            &gpu_uuids,
                            vram_cap_bytes,
                        );
                    }
                }
                OpsMsg::ShrinkVram {
                    conn_gen,
                    lease_id,
                    target_vram_cap_bytes,
                    deadline_ms,
                    reason,
                    gpu_indices,
                    gpu_uuids,
                } => {
                    if !shared.is_stopped_or_parked() && shared.is_gen_connected(conn_gen) {
                        shared.hooks.on_shrink_vram(
                            conn_gen,
                            &lease_id,
                            target_vram_cap_bytes,
                            deadline_ms,
                            &reason,
                            &gpu_indices,
                            &gpu_uuids,
                        );
                    }
                }
                OpsMsg::ExpandVram {
                    conn_gen,
                    lease_id,
                    new_vram_cap_bytes,
                    gpu_indices,
                    gpu_uuids,
                } => {
                    if !shared.is_stopped_or_parked() && shared.is_gen_connected(conn_gen) {
                        shared.hooks.on_expand_vram(
                            &lease_id,
                            new_vram_cap_bytes,
                            &gpu_indices,
                            &gpu_uuids,
                        );
                    }
                }
                OpsMsg::UpgradeRelease { conn_gen, lease_id } => {
                    if shared.is_stopped_or_parked() {
                        continue;
                    }
                    if !shared.is_gen_connected(conn_gen) {
                        continue;
                    }
                    let outcome =
                        shared
                            .hooks
                            .on_yield(&lease_id, DEFAULT_PARK_DRAIN_MS, "lease_upgrade");
                    if outcome.active_matched && shared.is_gen_connected(conn_gen) {
                        if outcome.all_workers_exited {
                            shared.clear_pending_release_for(conn_gen, &lease_id);
                            match shared.send_msg_for_gen(
                                conn_gen,
                                &ClientMsg::Release {
                                    lease_id,
                                    vram_bytes_remaining: outcome.vram_bytes_remaining,
                                },
                            ) {
                                Ok(true) => shared.hooks.after_lease_released(),
                                Ok(false) => {}
                                Err(err) => {
                                    shared.trigger_disconnect(
                                        conn_gen,
                                        format!(
                                            "external GPU arbiter upgrade Release send failed: {err}"
                                        ),
                                        &ops_tx,
                                    );
                                }
                            }
                        } else {
                            shared.set_pending_release(PendingLeaseRelease {
                                conn_gen,
                                lease_id,
                                kind: PendingReleaseKind::Release,
                            });
                        }
                    }
                }
                OpsMsg::CheckPendingRelease => {
                    let pending = shared
                        .state
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .pending_release
                        .clone();
                    let Some(pending) = pending else {
                        continue;
                    };
                    if !shared.is_gen_connected(pending.conn_gen) {
                        let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
                        if st
                            .pending_release
                            .as_ref()
                            .is_some_and(|p| p.conn_gen == pending.conn_gen)
                        {
                            st.pending_release = None;
                        }
                        continue;
                    }
                    let completed = match &pending.kind {
                        PendingReleaseKind::Released { .. } | PendingReleaseKind::Release => {
                            shared.hooks.try_complete_pending_release(&pending.lease_id)
                        }
                        PendingReleaseKind::PartialReleased {
                            released_gpu_indices,
                            ..
                        } => shared.hooks.try_complete_pending_partial_release(
                            &pending.lease_id,
                            released_gpu_indices,
                        ),
                    };
                    match completed {
                        PendingReleaseCompletion::StillBlocked => {}
                        PendingReleaseCompletion::Superseded => {
                            shared.clear_pending_release_for(pending.conn_gen, &pending.lease_id);
                        }
                        PendingReleaseCompletion::Ready {
                            vram_bytes_remaining,
                        } => {
                            shared.clear_pending_release_for(pending.conn_gen, &pending.lease_id);
                            let (wire, is_partial) = match pending.kind {
                                PendingReleaseKind::Released { resumable } => (
                                    ClientMsg::Released {
                                        lease_id: pending.lease_id.clone(),
                                        resumable,
                                        vram_bytes_remaining,
                                    },
                                    false,
                                ),
                                PendingReleaseKind::Release => (
                                    ClientMsg::Release {
                                        lease_id: pending.lease_id.clone(),
                                        vram_bytes_remaining,
                                    },
                                    false,
                                ),
                                PendingReleaseKind::PartialReleased {
                                    released_gpu_indices,
                                    released_gpu_uuids,
                                } => (
                                    ClientMsg::PartialReleased {
                                        lease_id: pending.lease_id.clone(),
                                        released_gpu_uuids,
                                        released_gpu_indices,
                                        vram_bytes_remaining,
                                    },
                                    true,
                                ),
                            };
                            match shared.send_msg_for_gen(pending.conn_gen, &wire) {
                                Ok(true) => {
                                    if is_partial {
                                        shared.hooks.after_partial_yield_released();
                                    } else {
                                        shared.hooks.after_lease_released();
                                    }
                                }
                                Ok(false) => {}
                                Err(err) => {
                                    tracing::warn!(
                                        target: crate::config::MACHINE,
                                        lease_id = %pending.lease_id,
                                        error = %err,
                                        "failed to send deferred lease release to external GPU arbiter"
                                    );
                                    shared.trigger_disconnect(
                                        pending.conn_gen,
                                        format!(
                                            "external GPU arbiter deferred release send failed: {err}"
                                        ),
                                        &ops_tx,
                                    );
                                }
                            }
                        }
                    }
                }
                OpsMsg::ParkNow { reason } => {
                    shared.perform_park_drain_and_notify(&reason);
                    break;
                }
                OpsMsg::Disconnected { conn_gen, reason } => {
                    {
                        let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
                        st.pending_release = None;
                    }
                    if !shared.is_stopped_or_final_parked() {
                        shared.hooks.on_disconnected(&reason);
                    }
                    {
                        let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
                        st.disconnected_drained_gen = st.disconnected_drained_gen.max(conn_gen);
                    }
                    shared.state_cv.notify_all();
                }
                OpsMsg::Reconnected => {
                    if !shared.is_stopped_or_final_parked() {
                        shared.hooks.on_reconnected();
                    }
                }
                OpsMsg::ReleaseStaleGrant { conn_gen, lease_id } => {
                    if shared.is_gen_connected(conn_gen) {
                        let _ = shared.send_msg_for_gen(
                            conn_gen,
                            &ClientMsg::Release {
                                lease_id,
                                vram_bytes_remaining: 0,
                            },
                        );
                    }
                }
                OpsMsg::Stop => break,
            }
        }
    }

    fn run_heartbeat_loop(shared: Arc<ClientShared>, ops_tx: mpsc::Sender<OpsMsg>) {
        let current_hb_interval = |shared: &ClientShared| {
            let ms = shared.heartbeat_interval_ms.load(Ordering::Acquire);
            Duration::from_millis(if ms == 0 {
                DEFAULT_HEARTBEAT_INTERVAL_MS
            } else {
                ms
            }
            .max(25))
        };
        let init_hb_interval = current_hb_interval(&shared);
        let mut next_hb = Instant::now() + init_hb_interval;
        let mut last_released_episode: Option<u64> = None;
        let mut next_idle_exit_retry: Option<Instant> = None;

        loop {
            let hb_interval = current_hb_interval(&shared);
            // Capture wake_seq BEFORE sampling runtime_status so any `notify_idle_changed()`
            // firing concurrently during status inspection skips `wait_timeout` cleanly (`P2-14`).
            let (
                wake_seq,
                idle_exit_pending,
                deferred_until,
                disconnected,
                conn_gen,
                has_pending_release,
            ) = {
                let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
                if st.stopped {
                    break;
                }
                let has_pending = st.pending_release.is_some();
                match st.parked.as_deref() {
                    Some("idle_exit_timeout") => (
                        st.idle_wake_seq,
                        true,
                        None,
                        st.disconnected.is_some(),
                        st.connection_gen,
                        has_pending,
                    ),
                    Some(_) => break,
                    None => (
                        st.idle_wake_seq,
                        false,
                        st.idle_exit_deferred_until.take(),
                        st.disconnected.is_some(),
                        st.connection_gen,
                        has_pending,
                    ),
                }
            };
            if let Some(at) = deferred_until {
                next_idle_exit_retry = Some(next_idle_exit_retry.map_or(at, |cur| cur.max(at)));
            }
            if idle_exit_pending {
                // Wait while the detached shutdown thread checks `Service::stop()`: exits
                // immediately if shutdown stops the client, or resumes heartbeats if deferred.
                let st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
                if st.stopped {
                    break;
                }
                if st.parked.as_deref() == Some("idle_exit_timeout") {
                    let _ = shared
                        .state_cv
                        .wait_timeout(st, Duration::from_millis(200))
                        .unwrap_or_else(|e| e.into_inner());
                }
                continue;
            }
            if has_pending_release && !disconnected {
                let _ = ops_tx.send(OpsMsg::CheckPendingRelease);
            }
            let now = Instant::now();
            let status = shared.hooks.runtime_status();

            if !status.has_active_or_waiting_work {
                if let Some(release_after) = shared.config.idle_vram_release {
                    if last_released_episode != Some(status.idle_episode)
                        && status.idle_duration >= release_after
                    {
                        // Mark this episode checked before/regardless of whether a lease was held
                        // so idle episodes with 0 VRAM never busy-spin at 200 Hz.
                        last_released_episode = Some(status.idle_episode);
                        if let Some(outcome) = shared.hooks.on_idle_vram_release_outcome() {
                            if let Some(lease_id) = outcome.lease_id {
                                if outcome.all_workers_exited {
                                    if shared.is_gen_connected(conn_gen) {
                                        shared.clear_pending_release_for(conn_gen, &lease_id);
                                        match shared.send_msg_for_gen(
                                            conn_gen,
                                            &ClientMsg::Release {
                                                lease_id: lease_id.clone(),
                                                vram_bytes_remaining: outcome.vram_bytes_remaining,
                                            },
                                        ) {
                                            Ok(true) => shared.hooks.after_lease_released(),
                                            Ok(false) => {}
                                            Err(err) => {
                                                tracing::warn!(
                                                    target: crate::config::MACHINE,
                                                    lease_id = %lease_id,
                                                    error = %err,
                                                    "failed to send voluntary Release to external GPU arbiter"
                                                );
                                                shared.trigger_disconnect(
                                                    conn_gen,
                                                    format!(
                                                        "external GPU arbiter idle Release send failed: {err}"
                                                    ),
                                                    &ops_tx,
                                                );
                                            }
                                        }
                                    }
                                } else {
                                    shared.set_pending_release(PendingLeaseRelease {
                                        conn_gen,
                                        lease_id,
                                        kind: PendingReleaseKind::Release,
                                    });
                                }
                            }
                        }
                    }
                }
                if let Some(exit_after) = shared.config.idle_exit {
                    let retry_ready = next_idle_exit_retry.is_none_or(|at| now >= at);
                    if status.idle_duration >= exit_after && retry_ready {
                        let unused = shared.hooks.unused_for();
                        if unused.is_some_and(|unused| unused >= exit_after) {
                            if shared.mark_parked("idle_exit_timeout".into()) {
                                tracing::info!(
                                    target: crate::config::MACHINE,
                                    idle_secs = unused.unwrap_or_default().as_secs(),
                                    "idle exit threshold reached; initiating clean park shutdown"
                                );
                                shared.perform_park_drain_and_notify("idle_exit_timeout");
                                continue;
                            }
                        } else {
                            // Used without the GPU, now or less than that ago: the next look is when it could be long enough.
                            let left = exit_after.saturating_sub(unused.unwrap_or_default());
                            next_idle_exit_retry = Some(now + left.max(Duration::from_millis(50)));
                        }
                    }
                }
            } else {
                next_idle_exit_retry = None;
            }

            if now >= next_hb {
                if !disconnected && shared.is_gen_connected(conn_gen) {
                    let fresh = shared.hooks.runtime_status();
                    let hb = ClientMsg::Heartbeat {
                        active_lease_id: fresh.active_lease_id,
                        idle_secs: fresh.idle_duration.as_secs(),
                        vram_bytes_used: fresh.vram_bytes_used,
                    };
                    if let Err(err) = shared.send_msg_for_gen(conn_gen, &hb) {
                        if !shared.is_stopped_or_parked() {
                            tracing::warn!(
                                target: crate::config::MACHINE,
                                error = %err,
                                "external GPU arbiter heartbeat send failed; triggering disconnect/reconnect"
                            );
                            shared.trigger_disconnect(
                                conn_gen,
                                format!("external GPU arbiter heartbeat send failed: {err}"),
                                &ops_tx,
                            );
                        }
                    }
                }
                next_hb = Instant::now() + hb_interval;
            }

            let mut wait = next_hb.saturating_duration_since(Instant::now());
            if has_pending_release && !disconnected {
                wait = wait.min(PENDING_RELEASE_RECHECK_INTERVAL);
            }
            if !status.has_active_or_waiting_work {
                if let Some(release_after) = shared.config.idle_vram_release {
                    if last_released_episode != Some(status.idle_episode) {
                        wait = wait.min(release_after.saturating_sub(status.idle_duration));
                    }
                }
                if let Some(exit_after) = shared.config.idle_exit {
                    if status.idle_duration < exit_after {
                        wait = wait.min(exit_after.saturating_sub(status.idle_duration));
                    } else if let Some(at) = next_idle_exit_retry {
                        wait = wait.min(at.saturating_duration_since(Instant::now()));
                    }
                }
            }
            if wait.is_zero() {
                wait = Duration::from_millis(5);
            }

            let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.stopped
                || st
                    .parked
                    .as_deref()
                    .is_some_and(|r| r != "idle_exit_timeout")
            {
                break;
            }
            if st.parked.as_deref() == Some("idle_exit_timeout")
                || st.idle_wake_seq != wake_seq
                || st.connection_gen != conn_gen
            {
                continue;
            }
            let (next_st, _) = shared
                .state_cv
                .wait_timeout(st, wait)
                .unwrap_or_else(|e| e.into_inner());
            st = next_st;
            if st.stopped
                || st
                    .parked
                    .as_deref()
                    .is_some_and(|r| r != "idle_exit_timeout")
            {
                break;
            }
        }
    }
}

#[cfg(not(unix))]
mod imp {
    use super::*;

    /// Non-Unix stub for [`ArbiterClient`] (`--gpu-arbiter-socket` is Unix-only).
    pub struct ArbiterClient {
        welcome: WelcomeInfo,
    }

    impl ArbiterClient {
        pub fn connect(
            _config: ArbiterClientConfig,
            _hooks: Arc<dyn ArbiterHooks>,
        ) -> io::Result<Arc<Self>> {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "--gpu-arbiter-socket is only supported on Unix platforms",
            ))
        }

        pub fn welcome(&self) -> &WelcomeInfo {
            &self.welcome
        }

        pub fn vram_share_bytes(&self) -> Option<u64> {
            self.welcome.vram_share_bytes.filter(|&b| b > 0)
        }

        pub fn is_parked(&self) -> bool {
            false
        }

        pub fn is_disconnected(&self) -> bool {
            true
        }

        pub fn request_lease_upgrade(&self, _lease_id: String) {}

        pub fn notify_idle_changed(&self) {}

        pub fn send_vram_shrunk(
            &self,
            _conn_gen: u64,
            _lease_id: String,
            _vram_cap_bytes: u64,
            _gpu_indices: Vec<u32>,
            _gpu_uuids: Vec<String>,
        ) -> bool {
            false
        }

        pub fn acquire_lease(
            &self,
            _req: LeaseRequest,
            _cancel: &CancelHandle,
        ) -> Result<LeaseGrant, ArbiterError> {
            Err(ArbiterError::Io(io::Error::new(
                io::ErrorKind::Unsupported,
                "--gpu-arbiter-socket is only supported on Unix platforms",
            )))
        }

        pub fn signal_stop(&self) {}

        pub fn stop(&self) {}
    }

    pub fn probe_welcome(_config: &ArbiterClientConfig) -> io::Result<WelcomeInfo> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "--gpu-arbiter-socket is only supported on Unix platforms",
        ))
    }
}

pub use imp::{ArbiterClient, probe_welcome};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_protocol_json_matches_cozy_arbiter_v1_byte_for_byte() {
        let hello_legacy = ClientMsg::Hello {
            protocol_version: 1,
            engine_version: "0.30.0-dev".into(),
            pid: 4242,
            lease_scoped_workers: true,
            supports_expand: false,
            supports_partial_yield: false,
            supports_vram_shrink: false,
        };
        assert_eq!(
            serde_json::to_value(&hello_legacy).unwrap(),
            serde_json::json!({
                "type": "hello",
                "protocol_version": 1,
                "engine_version": "0.30.0-dev",
                "pid": 4242,
                "lease_scoped_workers": true,
                "supports_expand": false
            })
        );
        let hello_elastic = ClientMsg::Hello {
            protocol_version: 1,
            engine_version: "0.30.0-dev".into(),
            pid: 4242,
            lease_scoped_workers: true,
            supports_expand: true,
            supports_partial_yield: true,
            supports_vram_shrink: true,
        };
        assert_eq!(
            serde_json::to_value(&hello_elastic).unwrap(),
            serde_json::json!({
                "type": "hello",
                "protocol_version": 1,
                "engine_version": "0.30.0-dev",
                "pid": 4242,
                "lease_scoped_workers": true,
                "supports_expand": true,
                "supports_partial_yield": true,
                "supports_vram_shrink": true
            })
        );
        // Unknown future ServerMsg types must deserialize as `Unknown` instead of failing frame
        // parsing and dropping the arbiter socket.
        let unknown_future: ServerMsg =
            serde_json::from_str(r#"{"type":"future_msg","payload":123,"extra":{"nested":true}}"#)
                .expect("future ServerMsg type must deserialize to Unknown");
        assert_eq!(unknown_future, ServerMsg::Unknown);
        // Missing `type` or malformed known variant must still fail loudly.
        assert!(serde_json::from_str::<ServerMsg>(r#"{"lease_id":"x"}"#).is_err());
        assert!(serde_json::from_str::<ServerMsg>(r#"{"type":"grant","request_id":"r1"}"#).is_err());

        let acquire = ClientMsg::AcquireLease {
            request_id: "req-1".into(),
            min_vram_bytes: 6 << 30,
            ideal_vram_bytes: 16 << 30,
            gpu_count: 1,
            min_gpus: None,
            ideal_gpus: None,
            priority: LeasePriority::High,
        };
        assert_eq!(
            serde_json::to_value(&acquire).unwrap(),
            serde_json::json!({
                "type": "acquire_lease",
                "request_id": "req-1",
                "min_vram_bytes": 6u64 << 30,
                "ideal_vram_bytes": 16u64 << 30,
                "gpu_count": 1,
                "priority": "high"
            })
        );
        let acquire_range = ClientMsg::AcquireLease {
            request_id: "req-range".into(),
            min_vram_bytes: 6 << 30,
            ideal_vram_bytes: 40 << 30,
            gpu_count: 4,
            min_gpus: Some(1),
            ideal_gpus: Some(4),
            priority: LeasePriority::Regular,
        };
        assert_eq!(
            serde_json::to_value(&acquire_range).unwrap(),
            serde_json::json!({
                "type": "acquire_lease",
                "request_id": "req-range",
                "min_vram_bytes": 6u64 << 30,
                "ideal_vram_bytes": 40u64 << 30,
                "gpu_count": 4,
                "min_gpus": 1,
                "ideal_gpus": 4,
                "priority": "regular"
            })
        );

        let partial_released = ClientMsg::PartialReleased {
            lease_id: "lease-7".into(),
            released_gpu_uuids: vec!["GPU-2".into(), "GPU-3".into()],
            released_gpu_indices: vec![2, 3],
            vram_bytes_remaining: 0,
        };
        assert_eq!(
            serde_json::to_value(&partial_released).unwrap(),
            serde_json::json!({
                "type": "partial_released",
                "lease_id": "lease-7",
                "released_gpu_uuids": ["GPU-2", "GPU-3"],
                "released_gpu_indices": [2, 3],
                "vram_bytes_remaining": 0
            })
        );

        let vram_shrunk = ClientMsg::VramShrunk {
            lease_id: "lease-7".into(),
            vram_cap_bytes: 47 << 30,
            gpu_indices: vec![0],
            gpu_uuids: vec!["GPU-0".into()],
        };
        assert_eq!(
            serde_json::to_value(&vram_shrunk).unwrap(),
            serde_json::json!({
                "type": "vram_shrunk",
                "lease_id": "lease-7",
                "vram_cap_bytes": 47u64 << 30,
                "gpu_indices": [0],
                "gpu_uuids": ["GPU-0"]
            })
        );
        let vram_shrunk_all = ClientMsg::VramShrunk {
            lease_id: "lease-7".into(),
            vram_cap_bytes: 47 << 30,
            gpu_indices: vec![],
            gpu_uuids: vec![],
        };
        assert_eq!(
            serde_json::to_value(&vram_shrunk_all).unwrap(),
            serde_json::json!({
                "type": "vram_shrunk",
                "lease_id": "lease-7",
                "vram_cap_bytes": 47u64 << 30
            })
        );

        let released = ClientMsg::Released {
            lease_id: "lease-7".into(),
            resumable: true,
            vram_bytes_remaining: 0,
        };
        assert_eq!(
            serde_json::to_value(&released).unwrap(),
            serde_json::json!({
                "type": "released",
                "lease_id": "lease-7",
                "resumable": true,
                "vram_bytes_remaining": 0
            })
        );

        let release = ClientMsg::Release {
            lease_id: "lease-7".into(),
            vram_bytes_remaining: 128 << 20,
        };
        assert_eq!(
            serde_json::to_value(&release).unwrap(),
            serde_json::json!({
                "type": "release",
                "lease_id": "lease-7",
                "vram_bytes_remaining": 128u64 << 20
            })
        );

        let hb = ClientMsg::Heartbeat {
            active_lease_id: None,
            idle_secs: 42,
            vram_bytes_used: 0,
        };
        assert_eq!(
            serde_json::to_value(&hb).unwrap(),
            serde_json::json!({
                "type": "heartbeat",
                "active_lease_id": null,
                "idle_secs": 42,
                "vram_bytes_used": 0
            })
        );

        let cases: &[(&str, ServerMsg)] = &[
            (
                r#"{"type":"welcome","protocol_version":1,"server_version":"arbiter/1.0","heartbeat_interval_ms":2500}"#,
                ServerMsg::Welcome {
                    protocol_version: 1,
                    server_version: "arbiter/1.0".into(),
                    heartbeat_interval_ms: 2500,
                    vram_share_bytes: None,
                    gpus: vec![],
                },
            ),
            (
                r#"{"type":"welcome","protocol_version":1,"server_version":"arbiter/1.1","heartbeat_interval_ms":2500,"vram_share_bytes":25769803776}"#,
                ServerMsg::Welcome {
                    protocol_version: 1,
                    server_version: "arbiter/1.1".into(),
                    heartbeat_interval_ms: 2500,
                    vram_share_bytes: Some(24 << 30),
                    gpus: vec![],
                },
            ),
            (
                r#"{"type":"welcome","protocol_version":1,"server_version":"arbiter/1.2","heartbeat_interval_ms":2500,"gpus":[{"index":0,"uuid":"GPU-00000000-0000-0000-0000-000000000000","model_name":"RTX PRO 6000","total_vram_bytes":103079215104,"pci_bus_id":"0000:01:00.0","compute_cap":"12.0","driver_version":"615.71.10"}]}"#,
                ServerMsg::Welcome {
                    protocol_version: 1,
                    server_version: "arbiter/1.2".into(),
                    heartbeat_interval_ms: 2500,
                    vram_share_bytes: None,
                    gpus: vec![WelcomeGpuInfo {
                        index: 0,
                        uuid: "GPU-00000000-0000-0000-0000-000000000000".into(),
                        model_name: "RTX PRO 6000".into(),
                        total_vram_bytes: 96 << 30,
                        pci_bus_id: Some("0000:01:00.0".into()),
                        compute_cap: Some("12.0".into()),
                        driver_version: Some("615.71.10".into()),
                    }],
                },
            ),
            (
                r#"{"type":"grant","request_id":"req-1","lease_id":"L1","gpu_indices":[0,1],"vram_cap_bytes":8589934592,"time_slice_ms":30000}"#,
                ServerMsg::Grant {
                    request_id: "req-1".into(),
                    lease_id: "L1".into(),
                    gpu_indices: vec![0, 1],
                    vram_cap_bytes: 8 << 30,
                    time_slice_ms: 30_000,
                },
            ),
            (
                r#"{"type":"denied","request_id":"req-2","reason":"busy","retry_after_ms":250}"#,
                ServerMsg::Denied {
                    request_id: "req-2".into(),
                    reason: "busy".into(),
                    retry_after_ms: Some(250),
                },
            ),
            (
                r#"{"type":"yield","lease_id":"L1","deadline_ms":5000,"reason":"higher_priority_peer"}"#,
                ServerMsg::Yield {
                    lease_id: "L1".into(),
                    deadline_ms: 5000,
                    reason: "higher_priority_peer".into(),
                    gpu_indices: vec![],
                    gpu_uuids: vec![],
                },
            ),
            (
                r#"{"type":"yield","lease_id":"L1","deadline_ms":2000,"reason":"partial_preempt","gpu_indices":[3],"gpu_uuids":["GPU-3"]}"#,
                ServerMsg::Yield {
                    lease_id: "L1".into(),
                    deadline_ms: 2000,
                    reason: "partial_preempt".into(),
                    gpu_indices: vec![3],
                    gpu_uuids: vec!["GPU-3".into()],
                },
            ),
            (
                r#"{"type":"expand_available","lease_id":"L1","gpu_uuids":["GPU-2","GPU-3"],"gpu_indices":[2,3],"vram_cap_bytes":50465865728}"#,
                ServerMsg::ExpandAvailable {
                    lease_id: "L1".into(),
                    gpu_uuids: vec!["GPU-2".into(), "GPU-3".into()],
                    gpu_indices: vec![2, 3],
                    vram_cap_bytes: 47 << 30,
                },
            ),
            (
                r#"{"type":"expand_available","lease_id":"L1","gpu_indices":[2,3],"vram_cap_bytes":50465865728}"#,
                ServerMsg::ExpandAvailable {
                    lease_id: "L1".into(),
                    gpu_uuids: vec![],
                    gpu_indices: vec![2, 3],
                    vram_cap_bytes: 47 << 30,
                },
            ),
            (
                r#"{"type":"shrink_vram","lease_id":"L1","target_vram_cap_bytes":50465865728,"deadline_ms":2000,"reason":"elastic_vram_fair_share","gpu_indices":[0],"gpu_uuids":["GPU-0"]}"#,
                ServerMsg::ShrinkVram {
                    lease_id: "L1".into(),
                    target_vram_cap_bytes: 47 << 30,
                    deadline_ms: 2000,
                    reason: "elastic_vram_fair_share".into(),
                    gpu_indices: vec![0],
                    gpu_uuids: vec!["GPU-0".into()],
                },
            ),
            (
                r#"{"type":"expand_vram","lease_id":"L1","new_vram_cap_bytes":100931731456,"gpu_indices":[0],"gpu_uuids":["GPU-0"]}"#,
                ServerMsg::ExpandVram {
                    lease_id: "L1".into(),
                    new_vram_cap_bytes: 94 << 30,
                    gpu_indices: vec![0],
                    gpu_uuids: vec!["GPU-0".into()],
                },
            ),
            (
                r#"{"type":"park_now","reason":"idle_reclaim"}"#,
                ServerMsg::ParkNow {
                    reason: "idle_reclaim".into(),
                },
            ),
            (
                r#"{"type":"error","message":"malformed"}"#,
                ServerMsg::Error {
                    message: "malformed".into(),
                },
            ),
        ];
        for (raw, expected) in cases {
            let decoded: ServerMsg = serde_json::from_str(raw).unwrap();
            assert_eq!(&decoded, expected);
            let mut buf = Vec::new();
            write_frame(&mut buf, expected).unwrap();
            let prefix = u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
            assert_eq!(prefix, buf.len() - 4);
            let roundtrip: Option<ServerMsg> = read_frame(&mut buf.as_slice()).unwrap();
            assert_eq!(roundtrip.as_ref(), Some(expected));
        }

        assert_eq!(LeasePriority::from(Priority::Interactive), LeasePriority::High);
        assert_eq!(LeasePriority::from(Priority::Normal), LeasePriority::Regular);
        assert_eq!(LeasePriority::from(Priority::Batch), LeasePriority::Flex);
        assert!(LeasePriority::Flex < LeasePriority::Regular);
        assert!(LeasePriority::Regular < LeasePriority::High);
    }

    #[test]
    fn framing_rejects_oversized_zero_and_truncated_frames_loudly() {
        // Oversized outbound frame (> 65,536 bytes).
        let huge = ClientMsg::Hello {
            protocol_version: 1,
            engine_version: "x".repeat(MAX_FRAME_BYTES),
            pid: 1,
            lease_scoped_workers: true,
            supports_expand: true,
            supports_partial_yield: true,
            supports_vram_shrink: true,
        };
        let err = encode_frame(&huge).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("exceeds maximum"));

        // Oversized inbound length prefix (65,537 bytes) rejected BEFORE allocation.
        let oversized_hdr = ((MAX_FRAME_BYTES as u32) + 1).to_be_bytes();
        let err = read_frame::<_, ServerMsg>(&mut oversized_hdr.as_slice()).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("oversized"));

        // Zero-length inbound frame rejected.
        let zero_hdr = 0u32.to_be_bytes();
        let err = read_frame::<_, ServerMsg>(&mut zero_hdr.as_slice()).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);

        // Truncated header rejected.
        let short_hdr = [0u8, 1];
        let err = read_frame::<_, ServerMsg>(&mut short_hdr.as_slice()).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);

        // Truncated payload rejected.
        let mut trunc_body = 10u32.to_be_bytes().to_vec();
        trunc_body.extend_from_slice(b"{}");
        let err = read_frame::<_, ServerMsg>(&mut trunc_body.as_slice()).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);

        // Clean EOF at boundary returns Ok(None).
        let empty: &[u8] = &[];
        assert_eq!(read_frame::<_, ServerMsg>(&mut &empty[..]).unwrap(), None);
    }

    #[cfg(unix)]
    mod unix_tests {
        use super::*;
        use std::os::unix::net::UnixListener;
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::sync::mpsc;
        use std::time::Instant;

        struct StubHooks {
            status: Mutex<ArbiterRuntimeStatus>,
            park_tx: Mutex<Option<mpsc::Sender<String>>>,
            idle_release_calls: AtomicU64,
        }

        impl StubHooks {
            fn new(status: ArbiterRuntimeStatus) -> (Arc<Self>, mpsc::Receiver<String>) {
                let (tx, rx) = mpsc::channel();
                (
                    Arc::new(Self {
                        status: Mutex::new(status),
                        park_tx: Mutex::new(Some(tx)),
                        idle_release_calls: AtomicU64::new(0),
                    }),
                    rx,
                )
            }
        }

        impl ArbiterHooks for StubHooks {
            fn runtime_status(&self) -> ArbiterRuntimeStatus {
                self.status.lock().unwrap().clone()
            }

            fn on_yield(&self, lease_id: &str, _deadline_ms: u64, _reason: &str) -> YieldReleaseOutcome {
                let mut st = self.status.lock().unwrap();
                let active_matched = st.active_lease_id.as_deref() == Some(lease_id);
                if active_matched {
                    st.active_lease_id = None;
                    st.vram_bytes_used = 0;
                }
                YieldReleaseOutcome {
                    active_matched,
                    resumable: true,
                    vram_bytes_remaining: 0,
                    all_workers_exited: true,
                }
            }

            fn on_idle_vram_release(&self) -> Option<(Option<String>, u64)> {
                let mut st = self.status.lock().unwrap();
                if st.has_active_or_waiting_work {
                    return None;
                }
                self.idle_release_calls.fetch_add(1, Ordering::AcqRel);
                let lease = st.active_lease_id.take();
                st.vram_bytes_used = 0;
                Some((lease, 0))
            }

            fn on_park_now(&self, reason: &str) -> bool {
                if let Some(tx) = self.park_tx.lock().unwrap().take() {
                    let _ = tx.send(reason.to_owned());
                }
                true
            }
        }

        #[test]
        fn handshake_rejects_protocol_version_mismatch_loudly() {
            let dir = tempfile::tempdir().unwrap();
            let sock = dir.path().join("arbiter.sock");
            let listener = UnixListener::bind(&sock).unwrap();

            let srv = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                let hello: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
                assert!(matches!(
                    hello,
                    ClientMsg::Hello {
                        protocol_version: 1,
                        lease_scoped_workers: true,
                        supports_expand: true,
                        supports_partial_yield: true,
                        ..
                    }
                ));
                write_frame(
                    &mut stream,
                    &ServerMsg::Welcome {
                        protocol_version: 99,
                        server_version: "future-arbiter/99".into(),
                        heartbeat_interval_ms: 1000,
                        vram_share_bytes: None,
                        gpus: vec![],
                    },
                )
                .unwrap();
            });

            let (hooks, _park_rx) = StubHooks::new(ArbiterRuntimeStatus::default());
            let err = ArbiterClient::connect(ArbiterClientConfig::new(&sock), hooks)
                .err()
                .expect("mismatched protocol version must fail");
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
            assert!(err.to_string().contains("protocol_version mismatch"));
            srv.join().unwrap();
        }

        #[test]
        fn denied_retry_after_retries_to_grant_and_honors_immediate_cancellation() {
            let dir = tempfile::tempdir().unwrap();
            let sock = dir.path().join("arbiter-deny.sock");
            let listener = UnixListener::bind(&sock).unwrap();

            let srv = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                let _hello: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
                write_frame(
                    &mut stream,
                    &ServerMsg::Welcome {
                        protocol_version: 1,
                        server_version: "mock/1".into(),
                        heartbeat_interval_ms: 60_000,
                        vram_share_bytes: None,
                        gpus: vec![],
                    },
                )
                .unwrap();

                let mut seen_acquires = 0u32;
                while let Ok(Some(msg)) = read_frame::<_, ClientMsg>(&mut stream) {
                    if let ClientMsg::AcquireLease { request_id, .. } = msg {
                        seen_acquires += 1;
                        match seen_acquires {
                            1 | 2 => {
                                write_frame(
                                    &mut stream,
                                    &ServerMsg::Denied {
                                        request_id,
                                        reason: "gpu_busy".into(),
                                        retry_after_ms: Some(15),
                                    },
                                )
                                .unwrap();
                            }
                            3 => {
                                write_frame(
                                    &mut stream,
                                    &ServerMsg::Grant {
                                        request_id,
                                        lease_id: "lease-retry-ok".into(),
                                        gpu_indices: vec![0],
                                        vram_cap_bytes: 8 << 30,
                                        time_slice_ms: 10_000,
                                    },
                                )
                                .unwrap();
                            }
                            4 => {
                                // Long retry_after_ms that MUST be interrupted immediately on cancel.
                                write_frame(
                                    &mut stream,
                                    &ServerMsg::Denied {
                                        request_id,
                                        reason: "long_wait".into(),
                                        retry_after_ms: Some(60_000),
                                    },
                                )
                                .unwrap();
                            }
                            5 => {
                                // Permanent denial (retry_after_ms: None) fails without retrying.
                                write_frame(
                                    &mut stream,
                                    &ServerMsg::Denied {
                                        request_id,
                                        reason: "exceeds_capacity".into(),
                                        retry_after_ms: None,
                                    },
                                )
                                .unwrap();
                            }
                            _ => {}
                        }
                    }
                }
                seen_acquires
            });

            let (hooks, _park_rx) = StubHooks::new(ArbiterRuntimeStatus::default());
            let mut cfg = ArbiterClientConfig::new(&sock);
            cfg.max_backoff = Duration::from_secs(60);
            let client = ArbiterClient::connect(cfg, hooks).unwrap();

            let req = LeaseRequest {
                min_vram_bytes: 4 << 30,
                ideal_vram_bytes: 8 << 30,
                gpu_count: 1,
                min_gpus: None,
                ideal_gpus: None,
                priority: LeasePriority::Regular,
            };

            // 1. Two transient denials -> 3rd attempt succeeds.
            let grant = client
                .acquire_lease(req.clone(), &CancelHandle::new())
                .expect("should succeed after transient Denied retries");
            assert_eq!(grant.lease_id, "lease-retry-ok");
            assert_eq!(grant.vram_cap_bytes, 8 << 30);

            // 2. Long retry_after_ms interrupted immediately on CancelHandle::cancel().
            let cancel = CancelHandle::new();
            let cancel_trigger = cancel.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(40));
                cancel_trigger.cancel();
            });
            let t0 = Instant::now();
            let err = client.acquire_lease(req.clone(), &cancel).unwrap_err();
            assert!(matches!(err, ArbiterError::Canceled), "expected Canceled, got {err:?}");
            assert!(
                t0.elapsed() < Duration::from_secs(2),
                "cancellation must interrupt 60s retry_after_ms promptly"
            );

            // 3. Permanent denial (retry_after_ms: None) fails cleanly without retrying.
            let err = client
                .acquire_lease(req, &CancelHandle::new())
                .unwrap_err();
            assert!(
                matches!(err, ArbiterError::Denied { ref reason } if reason == "exceeds_capacity"),
                "expected permanent Denied, got {err:?}"
            );

            client.stop();
            let total_acquires = srv.join().unwrap();
            assert_eq!(total_acquires, 5);
        }

        #[test]
        fn park_now_and_idle_vram_release_fire_cleanly() {
            let dir = tempfile::tempdir().unwrap();
            let sock = dir.path().join("arbiter-idle.sock");
            let listener = UnixListener::bind(&sock).unwrap();

            let (released_tx, released_rx) = mpsc::channel::<ClientMsg>();
            let srv = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                let _hello: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
                write_frame(
                    &mut stream,
                    &ServerMsg::Welcome {
                        protocol_version: 1,
                        server_version: "mock/1".into(),
                        heartbeat_interval_ms: 40,
                        vram_share_bytes: None,
                        gpus: vec![],
                    },
                )
                .unwrap();

                let mut sent_park = false;
                while let Ok(Some(msg)) = read_frame::<_, ClientMsg>(&mut stream) {
                    if matches!(msg, ClientMsg::Release { .. }) {
                        let _ = released_tx.send(msg);
                        if !sent_park {
                            sent_park = true;
                            write_frame(
                                &mut stream,
                                &ServerMsg::ParkNow {
                                    reason: "host_park".into(),
                                },
                            )
                            .unwrap();
                        }
                    }
                }
            });

            let (hooks, park_rx) = StubHooks::new(ArbiterRuntimeStatus {
                active_lease_id: Some("lease-idle-1".into()),
                idle_duration: Duration::from_millis(100),
                idle_episode: 1,
                vram_bytes_used: 4 << 30,
                has_active_or_waiting_work: false,
            });
            let mut cfg = ArbiterClientConfig::new(&sock);
            cfg.idle_vram_release = Some(Duration::from_millis(50));
            let client = ArbiterClient::connect(cfg, hooks.clone()).unwrap();

            let release_msg = released_rx
                .recv_timeout(Duration::from_secs(3))
                .expect("expected voluntary idle Release");
            assert_eq!(
                release_msg,
                ClientMsg::Release {
                    lease_id: "lease-idle-1".into(),
                    vram_bytes_remaining: 0,
                }
            );
            assert_eq!(hooks.idle_release_calls.load(Ordering::Acquire), 1);

            let park_reason = park_rx
                .recv_timeout(Duration::from_secs(3))
                .expect("expected ParkNow shutdown callback");
            assert_eq!(park_reason, "host_park");
            assert!(client.is_parked());

            client.stop();
            srv.join().unwrap();
        }

        #[test]
        fn idle_exit_timeout_releases_lease_and_triggers_clean_park_shutdown() {
            let dir = tempfile::tempdir().unwrap();
            let sock = dir.path().join("arbiter-idle-exit.sock");
            let listener = UnixListener::bind(&sock).unwrap();

            let (released_tx, released_rx) = mpsc::channel::<ClientMsg>();
            let srv = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                let _hello: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
                write_frame(
                    &mut stream,
                    &ServerMsg::Welcome {
                        protocol_version: 1,
                        server_version: "mock/1".into(),
                        heartbeat_interval_ms: 500,
                        vram_share_bytes: None,
                        gpus: vec![],
                    },
                )
                .unwrap();

                while let Ok(Some(msg)) = read_frame::<_, ClientMsg>(&mut stream) {
                    if matches!(msg, ClientMsg::Release { .. }) {
                        let _ = released_tx.send(msg);
                        break;
                    }
                }
            });

            let (hooks, park_rx) = StubHooks::new(ArbiterRuntimeStatus {
                active_lease_id: Some("lease-exit-1".into()),
                idle_duration: Duration::from_millis(80),
                idle_episode: 1,
                vram_bytes_used: 2 << 30,
                has_active_or_waiting_work: false,
            });
            let mut cfg = ArbiterClientConfig::new(&sock);
            cfg.idle_exit = Some(Duration::from_millis(40));
            let client = ArbiterClient::connect(cfg, hooks).unwrap();

            let rel = released_rx
                .recv_timeout(Duration::from_secs(3))
                .expect("expected Release on idle exit");
            assert_eq!(
                rel,
                ClientMsg::Release {
                    lease_id: "lease-exit-1".into(),
                    vram_bytes_remaining: 0,
                }
            );
            let reason = park_rx
                .recv_timeout(Duration::from_secs(3))
                .expect("expected clean park shutdown callback on idle exit");
            assert_eq!(reason, "idle_exit_timeout");
            assert!(client.is_parked());

            client.stop();
            srv.join().unwrap();
        }

        #[test]
        fn grant_vs_cancel_atomicity_and_malformed_grant_rejection() {
            let dir = tempfile::tempdir().unwrap();
            let sock = dir.path().join("arbiter-grant-atomic.sock");
            let listener = UnixListener::bind(&sock).unwrap();

            let (cancel_before_grant_tx, cancel_before_grant_rx) = mpsc::channel::<()>();
            let (stale_rel_tx, stale_rel_rx) = mpsc::channel::<String>();
            let (asked_third_tx, asked_third_rx) = mpsc::channel::<()>();
            let srv = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                let _hello: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
                write_frame(
                    &mut stream,
                    &ServerMsg::Welcome {
                        protocol_version: 1,
                        server_version: "mock/1".into(),
                        heartbeat_interval_ms: 60_000,
                        vram_share_bytes: None,
                        gpus: vec![],
                    },
                )
                .unwrap();

                let mut seq = 0u32;
                let mut releases = Vec::new();
                while let Ok(Some(msg)) = read_frame::<_, ClientMsg>(&mut stream) {
                    match msg {
                        ClientMsg::AcquireLease { request_id, .. } => {
                            seq += 1;
                            match seq {
                                // 1. Malformed Grant with empty gpu_indices -> rejected fail-closed + released.
                                1 => {
                                    write_frame(
                                        &mut stream,
                                        &ServerMsg::Grant {
                                            request_id,
                                            lease_id: "bad-empty-gpus".into(),
                                            gpu_indices: vec![],
                                            vram_cap_bytes: 8 << 30,
                                            time_slice_ms: 1000,
                                        },
                                    )
                                    .unwrap();
                                }
                                // 2. An error that names no request, then a malformed Grant with vram_cap_bytes == 0.
                                2 => {
                                    write_frame(&mut stream, &ServerMsg::Error { message: "unknown lease".into() }).unwrap();
                                    write_frame(
                                        &mut stream,
                                        &ServerMsg::Grant {
                                            request_id,
                                            lease_id: "bad-zero-vram".into(),
                                            gpu_indices: vec![0],
                                            vram_cap_bytes: 0,
                                            time_slice_ms: 1000,
                                        },
                                    )
                                    .unwrap();
                                }
                                // 3. Cancel beats Grant -> reader discards Grant and sends ReleaseStaleGrant once.
                                3 => {
                                    let _ = asked_third_tx.send(());
                                    let _ = cancel_before_grant_rx.recv_timeout(Duration::from_secs(2));
                                    write_frame(
                                        &mut stream,
                                        &ServerMsg::Grant {
                                            request_id,
                                            lease_id: "late-after-cancel".into(),
                                            gpu_indices: vec![0],
                                            vram_cap_bytes: 8 << 30,
                                            time_slice_ms: 1000,
                                        },
                                    )
                                    .unwrap();
                                }
                                // 4. Grant commits BEFORE cancel -> on_lease_granted fires once, NO conflicting Release!
                                4 => {
                                    write_frame(
                                        &mut stream,
                                        &ServerMsg::Grant {
                                            request_id,
                                            lease_id: "committed-grant".into(),
                                            gpu_indices: vec![0],
                                            vram_cap_bytes: 8 << 30,
                                            time_slice_ms: 1000,
                                        },
                                    )
                                    .unwrap();
                                }
                                _ => {}
                            }
                        }
                        ClientMsg::Release { lease_id, .. } => {
                            let _ = stale_rel_tx.send(lease_id.clone());
                            releases.push(lease_id);
                        }
                        _ => {}
                    }
                }
                releases
            });

            struct GrantHooks {
                granted: Mutex<Vec<String>>,
                cancel_after_grant: Mutex<Option<CancelHandle>>,
            }
            impl ArbiterHooks for GrantHooks {
                fn runtime_status(&self) -> ArbiterRuntimeStatus {
                    ArbiterRuntimeStatus::default()
                }
                fn on_lease_granted(&self, grant: &LeaseGrant) {
                    // Trigger cancel BEFORE completing `on_lease_granted` and sleep briefly so we
                    // prove `delivering = true` prevents `acquire_lease` from waking/returning
                    // until `on_lease_granted` finishes (`P0-3` + `P1-1`).
                    if let Some(c) = self.cancel_after_grant.lock().unwrap().take() {
                        c.cancel();
                        std::thread::sleep(Duration::from_millis(30));
                    }
                    self.granted.lock().unwrap().push(grant.lease_id.clone());
                }
                fn on_yield(&self, _: &str, _: u64, _: &str) -> YieldReleaseOutcome {
                    YieldReleaseOutcome::default()
                }
                fn on_idle_vram_release(&self) -> Option<(Option<String>, u64)> {
                    None
                }
                fn on_park_now(&self, _: &str) -> bool {
                    true
                }
            }

            let hooks = Arc::new(GrantHooks {
                granted: Mutex::new(Vec::new()),
                cancel_after_grant: Mutex::new(None),
            });
            let client = ArbiterClient::connect(ArbiterClientConfig::new(&sock), hooks.clone()).unwrap();
            let req = LeaseRequest {
                min_vram_bytes: 4 << 30,
                ideal_vram_bytes: 8 << 30,
                gpu_count: 1,
                min_gpus: None,
                ideal_gpus: None,
                priority: LeasePriority::Regular,
            };

            // 1 to 3: a malformed grant and an error end no request, it's asked for again. Then a cancel beats the grant: `Canceled`,
            // `on_lease_granted` is never called, and the grant that comes too late is given back.
            let c3 = CancelHandle::new();
            let c3_bg = c3.clone();
            std::thread::spawn(move || {
                asked_third_rx.recv_timeout(Duration::from_secs(5)).expect("it asks a third time");
                c3_bg.cancel();
                std::thread::sleep(Duration::from_millis(25));
                let _ = cancel_before_grant_tx.send(());
            });
            assert!(matches!(
                client.acquire_lease(req.clone(), &c3),
                Err(ArbiterError::Canceled)
            ));
            // Wait until reader discarded and released `late-after-cancel`.
            let mut seen_stale = false;
            for _ in 0..5 {
                if let Ok(id) = stale_rel_rx.recv_timeout(Duration::from_secs(2)) {
                    if id == "late-after-cancel" {
                        seen_stale = true;
                        break;
                    }
                }
            }
            assert!(seen_stale, "expected ReleaseStaleGrant for late-after-cancel");
            assert!(hooks.granted.lock().unwrap().is_empty());

            // 4: Cancel fires right AFTER reader committed delivery -> Ok(committed-grant), NO Release!
            let c4 = CancelHandle::new();
            *hooks.cancel_after_grant.lock().unwrap() = Some(c4.clone());
            let grant = client
                .acquire_lease(req, &c4)
                .expect("committed grant must return Ok even if cancel raced immediately after");
            assert_eq!(grant.lease_id, "committed-grant");
            assert_eq!(*hooks.granted.lock().unwrap(), vec!["committed-grant"]);

            std::thread::sleep(Duration::from_millis(40));
            client.stop();
            let releases = srv.join().unwrap();
            assert!(
                !releases.iter().any(|id| id == "committed-grant"),
                "committed grant must NOT receive conflicting Release: {releases:?}"
            );
        }

        #[test]
        fn idle_release_fires_once_per_episode_without_busy_spin_and_defers_idle_exit_when_busy() {
            const IDLE_EXIT: Duration = Duration::from_millis(1_000);
            let dir = tempfile::tempdir().unwrap();
            let sock = dir.path().join("arbiter-episode.sock");
            let listener = UnixListener::bind(&sock).unwrap();

            let srv = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                let _hello: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
                write_frame(
                    &mut stream,
                    &ServerMsg::Welcome {
                        protocol_version: 1,
                        server_version: "mock/1".into(),
                        heartbeat_interval_ms: 5_000,
                        vram_share_bytes: None,
                        gpus: vec![],
                    },
                )
                .unwrap();
                while let Ok(Some(_)) = read_frame::<_, ClientMsg>(&mut stream) {}
            });

            struct EpisodeHooks {
                status: Mutex<ArbiterRuntimeStatus>,
                idle_calls: AtomicU64,
                unused_since: Mutex<Option<Instant>>,
                park_tx: Mutex<Option<mpsc::Sender<String>>>,
            }
            impl ArbiterHooks for EpisodeHooks {
                fn runtime_status(&self) -> ArbiterRuntimeStatus {
                    self.status.lock().unwrap().clone()
                }
                fn on_yield(&self, _: &str, _: u64, _: &str) -> YieldReleaseOutcome {
                    YieldReleaseOutcome::default()
                }
                fn on_idle_vram_release(&self) -> Option<(Option<String>, u64)> {
                    self.idle_calls.fetch_add(1, Ordering::AcqRel);
                    None
                }
                fn unused_for(&self) -> Option<Duration> {
                    self.unused_since.lock().unwrap().map(|since| since.elapsed())
                }
                fn on_park_now(&self, reason: &str) -> bool {
                    if let Some(tx) = self.park_tx.lock().unwrap().take() {
                        let _ = tx.send(reason.to_owned());
                    }
                    true
                }
            }

            let (park_tx, park_rx) = mpsc::channel();
            let hooks = Arc::new(EpisodeHooks {
                status: Mutex::new(ArbiterRuntimeStatus {
                    active_lease_id: None,
                    idle_duration: IDLE_EXIT * 9,
                    idle_episode: 1,
                    vram_bytes_used: 0,
                    has_active_or_waiting_work: false,
                }),
                idle_calls: AtomicU64::new(0),
                unused_since: Mutex::new(None),
                park_tx: Mutex::new(Some(park_tx)),
            });
            let mut cfg = ArbiterClientConfig::new(&sock);
            cfg.idle_vram_release = Some(Duration::from_millis(20));
            cfg.idle_exit = Some(IDLE_EXIT);
            let client = ArbiterClient::connect(cfg, hooks.clone()).unwrap();

            // Wait 120ms: episode 1 MUST call on_idle_vram_release ONCE (zero 200 Hz busy-spin!)
            // and MUST NOT park while something uses the machine (`P0-5`, `P1-8`).
            std::thread::sleep(Duration::from_millis(120));
            assert_eq!(
                hooks.idle_calls.load(Ordering::Acquire),
                1,
                "idle episode 1 must not busy-spin"
            );
            assert!(!client.is_parked(), "idle_exit must defer while something uses the machine");

            // Simulate a fast sub-5s job completing -> bumps idle_episode 1 -> 2 and notifies!
            // With the machine still in use, episode 2 MUST call on_idle_vram_release ONCE
            // without busy-spinning and keep deferring idle_exit (`P0-5`, `P1-8`).
            {
                let mut st = hooks.status.lock().unwrap();
                st.idle_episode = 2;
                st.idle_duration = IDLE_EXIT * 2;
            }
            client.notify_idle_changed();
            std::thread::sleep(Duration::from_millis(120));
            assert_eq!(
                hooks.idle_calls.load(Ordering::Acquire),
                2,
                "episode 2 after fast job must trigger idle release exactly once without busy-spin"
            );
            assert!(!client.is_parked(), "idle_exit must remain deferred while busy");

            // Once non-GPU work ends, idle_exit fires after its whole time and not twice that.
            let ended = Instant::now();
            *hooks.unused_since.lock().unwrap() = Some(ended);
            client.notify_idle_changed();

            let reason = park_rx
                .recv_timeout(IDLE_EXIT * 5)
                .expect("clearing non-GPU busy gate should trigger idle_exit cleanly");
            assert_eq!(reason, "idle_exit_timeout");
            assert!((IDLE_EXIT..IDLE_EXIT * 2).contains(&ended.elapsed()), "{:?}", ended.elapsed());

            client.stop();
            srv.join().unwrap();
        }

        #[test]
        fn peer_uid_validation_accepts_self_and_root_and_rejects_other_uids() {
            let my_uid = platform::process::effective_uid();
            imp::validate_peer_uid(my_uid, my_uid).expect("same UID must be accepted");
            imp::validate_peer_uid(0, my_uid).expect("root UID 0 must be accepted");
            let untrusted = if my_uid == u32::MAX { 1 } else { my_uid + 1 };
            let err = imp::validate_peer_uid(untrusted, my_uid)
                .expect_err("untrusted non-root UID must be rejected");
            assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
            assert!(
                err.to_string().contains("untrusted uid"),
                "unexpected error message: {err}"
            );
        }

        #[test]
        fn reconnect_with_backoff_and_heartbeat_send_failure_recovers_cleanly() {
            let dir = tempfile::tempdir().unwrap();
            let sock = dir.path().join("arbiter-reconnect.sock");
            let listener = UnixListener::bind(&sock).unwrap();

            let (hb2_tx, hb2_rx) = mpsc::channel::<()>();
            let (disc_seen_tx, disc_seen_rx) = mpsc::channel::<()>();
            let srv = std::thread::spawn(move || {
                // Connection 1: complete handshake, wait for 1st heartbeat, then close ONLY our
                // read end (`Shutdown::Read`) while keeping our write end open so `arbiter-rx`
                // sees NO EOF — forcing `run_heartbeat_loop`'s next `Heartbeat` write to fail
                // with EPIPE and trigger disconnect/reconnect (`#6231` Fix #4)!
                {
                    let (mut stream, _) = listener.accept().unwrap();
                    let _hello: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
                    write_frame(
                        &mut stream,
                        &ServerMsg::Welcome {
                            protocol_version: 1,
                            server_version: "mock/1".into(),
                            heartbeat_interval_ms: 30,
                            vram_share_bytes: Some(24 << 30),
                            gpus: vec![],
                        },
                    )
                    .unwrap();
                    let _hb = read_frame::<_, ClientMsg>(&mut stream).unwrap();
                    let _ = stream.shutdown(std::net::Shutdown::Read);
                    let _ = disc_seen_rx.recv_timeout(Duration::from_secs(3));
                    drop(stream);
                }

                // Connection 2: accept automatic backoff reconnect, verify fresh Hello, send
                // Welcome #2, observe heartbeat resuming AND serve a fresh AcquireLease!
                let (mut stream, _) = listener.accept().unwrap();
                let hello2: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
                assert!(matches!(hello2, ClientMsg::Hello { protocol_version: 1, .. }));
                write_frame(
                    &mut stream,
                    &ServerMsg::Welcome {
                        protocol_version: 1,
                        server_version: "mock/2".into(),
                        heartbeat_interval_ms: 30,
                        vram_share_bytes: Some(48 << 30),
                        gpus: vec![],
                    },
                )
                .unwrap();

                let mut saw_hb2 = false;
                while let Ok(Some(msg)) = read_frame::<_, ClientMsg>(&mut stream) {
                    match msg {
                        ClientMsg::Heartbeat { .. } => {
                            if !saw_hb2 {
                                saw_hb2 = true;
                                let _ = hb2_tx.send(());
                            }
                        }
                        ClientMsg::AcquireLease { request_id, .. } => {
                            write_frame(
                                &mut stream,
                                &ServerMsg::Grant {
                                    request_id,
                                    lease_id: "lease-after-reconnect".into(),
                                    gpu_indices: vec![0],
                                    vram_cap_bytes: 8 << 30,
                                    time_slice_ms: 10_000,
                                },
                            )
                            .unwrap();
                        }
                        _ => {}
                    }
                }
            });

            struct ReconnectHooks {
                disc_tx: Mutex<Option<mpsc::Sender<String>>>,
                reconn_tx: Mutex<Option<mpsc::Sender<()>>>,
            }
            impl ArbiterHooks for ReconnectHooks {
                fn runtime_status(&self) -> ArbiterRuntimeStatus {
                    ArbiterRuntimeStatus::default()
                }
                fn on_yield(&self, _: &str, _: u64, _: &str) -> YieldReleaseOutcome {
                    YieldReleaseOutcome::default()
                }
                fn on_idle_vram_release(&self) -> Option<(Option<String>, u64)> {
                    None
                }
                fn on_park_now(&self, _: &str) -> bool {
                    true
                }
                fn on_disconnected(&self, reason: &str) {
                    if let Some(tx) = self.disc_tx.lock().unwrap().take() {
                        let _ = tx.send(reason.to_owned());
                    }
                }
                fn on_reconnected(&self) {
                    if let Some(tx) = self.reconn_tx.lock().unwrap().take() {
                        let _ = tx.send(());
                    }
                }
            }

            let (disc_tx, disc_rx) = mpsc::channel();
            let (reconn_tx, reconn_rx) = mpsc::channel();
            let hooks = Arc::new(ReconnectHooks {
                disc_tx: Mutex::new(Some(disc_tx)),
                reconn_tx: Mutex::new(Some(reconn_tx)),
            });
            let client =
                ArbiterClient::connect(ArbiterClientConfig::new(&sock), hooks).expect("connect");
            assert_eq!(client.vram_share_bytes(), Some(24 << 30));

            let disc_reason = disc_rx
                .recv_timeout(Duration::from_secs(3))
                .expect("expected heartbeat send failure to trigger disconnect callback");
            assert!(
                disc_reason.contains("heartbeat send failed"),
                "expected heartbeat-triggered disconnect reason, got: {disc_reason}"
            );
            let _ = disc_seen_tx.send(());

            reconn_rx
                .recv_timeout(Duration::from_secs(3))
                .expect("expected automatic reconnect with bounded backoff");
            assert!(!client.is_disconnected());
            assert_eq!(
                client.vram_share_bytes(),
                Some(48 << 30),
                "reconnected Welcome.vram_share_bytes must refresh live client share"
            );

            hb2_rx
                .recv_timeout(Duration::from_secs(3))
                .expect("heartbeats must resume on reconnected socket (hb thread stayed alive)");

            let grant = client
                .acquire_lease(
                    LeaseRequest {
                        min_vram_bytes: 4 << 30,
                        ideal_vram_bytes: 8 << 30,
                        gpu_count: 1,
                        min_gpus: None,
                        ideal_gpus: None,
                        priority: LeasePriority::Regular,
                    },
                    &CancelHandle::new(),
                )
                .expect("acquire after reconnect must succeed");
            assert_eq!(grant.lease_id, "lease-after-reconnect");

            client.stop();
            srv.join().unwrap();
        }

        #[test]
        fn slow_gen1_yield_and_disconnect_drain_finishes_before_gen2_reconnects_and_never_leaks_to_gen2()
        {
            let dir = tempfile::tempdir().unwrap();
            let sock = dir.path().join("arbiter-cross-gen-p0.sock");
            let listener = UnixListener::bind(&sock).unwrap();

            let timeline: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
            let gen2_msgs: Arc<Mutex<Vec<ClientMsg>>> = Arc::new(Mutex::new(Vec::new()));
            let timeline_srv = Arc::clone(&timeline);
            let gen2_msgs_srv = Arc::clone(&gen2_msgs);
            let (yield_entered_tx, yield_entered_rx) = mpsc::channel::<()>();

            let srv = std::thread::spawn(move || {
                // Generation 1: grant lease-gen1, send Yield, wait until client enters slow
                // on_yield, then abruptly drop socket #1 so disconnect races with slow Yield!
                {
                    let (mut stream, _) = listener.accept().unwrap();
                    let _hello: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
                    write_frame(
                        &mut stream,
                        &ServerMsg::Welcome {
                            protocol_version: 1,
                            server_version: "mock/gen1".into(),
                            heartbeat_interval_ms: 60_000,
                            vram_share_bytes: None,
                            gpus: vec![],
                        },
                    )
                    .unwrap();
                    if let Ok(Some(ClientMsg::AcquireLease { request_id, .. })) =
                        read_frame::<_, ClientMsg>(&mut stream)
                    {
                        write_frame(
                            &mut stream,
                            &ServerMsg::Grant {
                                request_id,
                                lease_id: "lease-gen1".into(),
                                gpu_indices: vec![0],
                                vram_cap_bytes: 8 << 30,
                                time_slice_ms: 10_000,
                            },
                        )
                        .unwrap();
                    }
                    write_frame(
                        &mut stream,
                        &ServerMsg::Yield {
                            lease_id: "lease-gen1".into(),
                            deadline_ms: 5_000,
                            reason: "preempt".into(),
                            gpu_indices: vec![],
                            gpu_uuids: vec![],
                        },
                    )
                    .unwrap();
                    let _ = yield_entered_rx.recv_timeout(Duration::from_secs(3));
                    let _ = stream.shutdown(std::net::Shutdown::Both);
                    drop(stream);
                }

                // Generation 2: MUST NOT accept reconnect until gen1 on_yield AND on_disconnected
                // have BOTH finished draining!
                let (mut stream, _) = listener.accept().unwrap();
                timeline_srv.lock().unwrap().push("gen2_accepted".into());
                let _hello2: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
                write_frame(
                    &mut stream,
                    &ServerMsg::Welcome {
                        protocol_version: 1,
                        server_version: "mock/gen2".into(),
                        heartbeat_interval_ms: 60_000,
                        vram_share_bytes: None,
                        gpus: vec![],
                    },
                )
                .unwrap();

                while let Ok(Some(msg)) = read_frame::<_, ClientMsg>(&mut stream) {
                    gen2_msgs_srv.lock().unwrap().push(msg.clone());
                    if let ClientMsg::AcquireLease { request_id, .. } = msg {
                        write_frame(
                            &mut stream,
                            &ServerMsg::Grant {
                                request_id,
                                lease_id: "lease-gen2".into(),
                                gpu_indices: vec![0],
                                vram_cap_bytes: 8 << 30,
                                time_slice_ms: 10_000,
                            },
                        )
                        .unwrap();
                    }
                }
            });

            struct SlowGen1Hooks {
                timeline: Arc<Mutex<Vec<String>>>,
                yield_entered_tx: Mutex<Option<mpsc::Sender<()>>>,
                reconn_tx: Mutex<Option<mpsc::Sender<()>>>,
                after_released_calls: AtomicU64,
                active_lease: Mutex<Option<String>>,
            }
            impl ArbiterHooks for SlowGen1Hooks {
                fn runtime_status(&self) -> ArbiterRuntimeStatus {
                    ArbiterRuntimeStatus {
                        active_lease_id: self.active_lease.lock().unwrap().clone(),
                        ..Default::default()
                    }
                }
                fn on_lease_granted(&self, grant: &LeaseGrant) {
                    *self.active_lease.lock().unwrap() = Some(grant.lease_id.clone());
                }
                fn on_yield(&self, lease_id: &str, _: u64, _: &str) -> YieldReleaseOutcome {
                    if let Some(tx) = self.yield_entered_tx.lock().unwrap().take() {
                        let _ = tx.send(());
                    }
                    // Exceed the 200ms initial reconnect backoff to prove gen2 waits for drain!
                    std::thread::sleep(Duration::from_millis(320));
                    let mut active = self.active_lease.lock().unwrap();
                    if active.as_deref() == Some(lease_id) {
                        *active = None;
                    }
                    self.timeline.lock().unwrap().push("gen1_yield_done".into());
                    YieldReleaseOutcome {
                        active_matched: true,
                        resumable: true,
                        vram_bytes_remaining: 0,
                        all_workers_exited: true,
                    }
                }
                fn after_lease_released(&self) {
                    self.after_released_calls.fetch_add(1, Ordering::AcqRel);
                }
                fn on_idle_vram_release(&self) -> Option<(Option<String>, u64)> {
                    None
                }
                fn on_park_now(&self, _: &str) -> bool {
                    true
                }
                fn on_disconnected(&self, _: &str) {
                    std::thread::sleep(Duration::from_millis(120));
                    *self.active_lease.lock().unwrap() = None;
                    self.timeline
                        .lock()
                        .unwrap()
                        .push("gen1_disconnected_done".into());
                }
                fn on_reconnected(&self) {
                    self.timeline.lock().unwrap().push("gen2_reconnected".into());
                    if let Some(tx) = self.reconn_tx.lock().unwrap().take() {
                        let _ = tx.send(());
                    }
                }
            }

            let (reconn_tx, reconn_rx) = mpsc::channel();
            let hooks = Arc::new(SlowGen1Hooks {
                timeline: Arc::clone(&timeline),
                yield_entered_tx: Mutex::new(Some(yield_entered_tx)),
                reconn_tx: Mutex::new(Some(reconn_tx)),
                after_released_calls: AtomicU64::new(0),
                active_lease: Mutex::new(None),
            });
            let client =
                ArbiterClient::connect(ArbiterClientConfig::new(&sock), hooks.clone()).unwrap();
            let req = LeaseRequest {
                min_vram_bytes: 4 << 30,
                ideal_vram_bytes: 8 << 30,
                gpu_count: 1,
                min_gpus: None,
                ideal_gpus: None,
                priority: LeasePriority::Regular,
            };

            let g1 = client.acquire_lease(req.clone(), &CancelHandle::new()).unwrap();
            assert_eq!(g1.lease_id, "lease-gen1");

            reconn_rx
                .recv_timeout(Duration::from_secs(4))
                .expect("gen2 must reconnect cleanly after gen1 finishes draining");

            let g2 = client.acquire_lease(req, &CancelHandle::new()).unwrap();
            assert_eq!(g2.lease_id, "lease-gen2");
            assert_eq!(
                hooks.active_lease.lock().unwrap().as_deref(),
                Some("lease-gen2"),
                "gen2 lease must stay intact and never be revoked by stale gen1 drain"
            );

            client.stop();
            srv.join().unwrap();

            let events = timeline.lock().unwrap().clone();
            assert_eq!(
                events,
                vec![
                    "gen1_yield_done",
                    "gen1_disconnected_done",
                    "gen2_accepted",
                    "gen2_reconnected",
                ],
                "gen1 yield + disconnect drain MUST finish strictly before gen2 connects: {events:?}"
            );
            assert_eq!(
                hooks.after_released_calls.load(Ordering::Acquire),
                0,
                "stale gen1 yield after disconnect must NOT call after_lease_released"
            );
            let msgs = gen2_msgs.lock().unwrap().clone();
            assert!(
                !msgs.iter().any(|m| matches!(
                    m,
                    ClientMsg::Released { lease_id, .. } | ClientMsg::Release { lease_id, .. }
                        if lease_id == "lease-gen1"
                )),
                "stale gen1 Released/Release MUST NEVER leak onto gen2 socket: {msgs:?}"
            );
        }

        #[test]
        fn unknown_server_msg_is_skipped_without_dropping_connection() {
            let dir = tempfile::tempdir().unwrap();
            let sock = dir.path().join("arbiter-unknown-msg.sock");
            let listener = UnixListener::bind(&sock).unwrap();

            let (released_tx, released_rx) = mpsc::channel::<String>();
            let (done_tx, done_rx) = mpsc::channel::<()>();
            let srv = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                let hello: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
                assert!(matches!(
                    hello,
                    ClientMsg::Hello {
                        lease_scoped_workers: true,
                        supports_expand: true,
                        supports_partial_yield: true,
                        ..
                    }
                ));
                write_frame(
                    &mut stream,
                    &ServerMsg::Welcome {
                        protocol_version: 1,
                        server_version: "mock/1.2".into(),
                        heartbeat_interval_ms: 60_000,
                        vram_share_bytes: None,
                        gpus: vec![],
                    },
                )
                .unwrap();

                // Emit two forward-compatible unknown server frames BEFORE any Grant.
                write_frame(
                    &mut stream,
                    &serde_json::json!({
                        "type": "future_telemetry",
                        "lease_id": "lease-0",
                        "gpu_indices": [1, 2],
                    }),
                )
                .unwrap();
                write_frame(
                    &mut stream,
                    &serde_json::json!({
                        "type": "future_msg",
                        "payload": {"nested": true},
                    }),
                )
                .unwrap();

                while let Ok(Some(msg)) = read_frame::<_, ClientMsg>(&mut stream) {
                    match msg {
                        ClientMsg::AcquireLease { request_id, .. } => {
                            write_frame(
                                &mut stream,
                                &ServerMsg::Grant {
                                    request_id,
                                    lease_id: "lease-after-unknown".into(),
                                    gpu_indices: vec![0],
                                    vram_cap_bytes: 8 << 30,
                                    time_slice_ms: 30_000,
                                },
                            )
                            .unwrap();
                            // Send another unknown message mid-lease right before Yield.
                            write_frame(
                                &mut stream,
                                &serde_json::json!({
                                    "type": "future_notice",
                                    "lease_id": "lease-after-unknown",
                                    "gpu_indices": [1],
                                }),
                            )
                            .unwrap();
                            write_frame(
                                &mut stream,
                                &ServerMsg::Yield {
                                    lease_id: "lease-after-unknown".into(),
                                    deadline_ms: 5_000,
                                    reason: "test_yield".into(),
                                    gpu_indices: vec![],
                                    gpu_uuids: vec![],
                                },
                            )
                            .unwrap();
                        }
                        ClientMsg::Released { lease_id, .. } => {
                            let _ = released_tx.send(lease_id);
                            let _ = done_rx.recv_timeout(Duration::from_secs(5));
                            break;
                        }
                        _ => {}
                    }
                }
            });

            struct UnknownMsgHooks {
                disconnected: AtomicU64,
            }
            impl ArbiterHooks for UnknownMsgHooks {
                fn runtime_status(&self) -> ArbiterRuntimeStatus {
                    ArbiterRuntimeStatus::default()
                }
                fn on_lease_granted(&self, _: &LeaseGrant) {}
                fn on_yield(&self, _: &str, _: u64, _: &str) -> YieldReleaseOutcome {
                    YieldReleaseOutcome {
                        active_matched: true,
                        resumable: true,
                        vram_bytes_remaining: 0,
                        all_workers_exited: true,
                    }
                }
                fn on_idle_vram_release(&self) -> Option<(Option<String>, u64)> {
                    None
                }
                fn on_park_now(&self, _: &str) -> bool {
                    true
                }
                fn on_disconnected(&self, _: &str) {
                    self.disconnected.fetch_add(1, Ordering::AcqRel);
                }
            }

            let hooks = Arc::new(UnknownMsgHooks {
                disconnected: AtomicU64::new(0),
            });
            let client =
                ArbiterClient::connect(ArbiterClientConfig::new(&sock), hooks.clone()).unwrap();

            let grant = client
                .acquire_lease(
                    LeaseRequest {
                        min_vram_bytes: 4 << 30,
                        ideal_vram_bytes: 8 << 30,
                        gpu_count: 1,
                        min_gpus: None,
                        ideal_gpus: None,
                        priority: LeasePriority::Regular,
                    },
                    &CancelHandle::new(),
                )
                .expect("acquire must succeed after unknown server messages");
            assert_eq!(grant.lease_id, "lease-after-unknown");
            assert_eq!(
                released_rx
                    .recv_timeout(Duration::from_secs(3))
                    .expect("Yield after unknown message must still complete Released"),
                "lease-after-unknown"
            );
            assert!(!client.is_disconnected());
            assert_eq!(
                hooks.disconnected.load(Ordering::Acquire),
                0,
                "unknown server messages must NEVER trigger socket disconnect"
            );

            let _ = done_tx.send(());
            client.stop();
            srv.join().unwrap();
        }

        #[test]
        fn uds_roundtrip_hello_partial_yield_and_expand_available() {
            let dir = tempfile::tempdir().unwrap();
            let sock = dir.path().join("arbiter-width-elasticity.sock");
            let listener = UnixListener::bind(&sock).unwrap();
            let (done_tx, done_rx) = mpsc::channel::<()>();

            let srv = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                let hello: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
                assert!(
                    matches!(
                        hello,
                        ClientMsg::Hello {
                            protocol_version: 1,
                            lease_scoped_workers: true,
                            supports_expand: true,
                            supports_partial_yield: true,
                            ..
                        }
                    ),
                    "Hello must advertise lease_scoped_workers=true, supports_expand=true, supports_partial_yield=true, got {hello:?}"
                );
                write_frame(
                    &mut stream,
                    &ServerMsg::Welcome {
                        protocol_version: 1,
                        server_version: "arbiter/width".into(),
                        heartbeat_interval_ms: 60_000,
                        vram_share_bytes: Some(24 << 30),
                        gpus: vec![],
                    },
                )
                .unwrap();

                let acq: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
                let req_id = match acq {
                    ClientMsg::AcquireLease {
                        request_id,
                        gpu_count: 4,
                        min_gpus: Some(1),
                        ideal_gpus: Some(4),
                        ..
                    } => request_id,
                    other => panic!("expected AcquireLease min_gpus=1 ideal_gpus=4, got {other:?}"),
                };
                write_frame(
                    &mut stream,
                    &ServerMsg::Grant {
                        request_id: req_id,
                        lease_id: "lease-width".into(),
                        gpu_indices: vec![0, 1, 2, 3],
                        vram_cap_bytes: 94 << 30,
                        time_slice_ms: 15_000,
                    },
                )
                .unwrap();

                // 1. Partial Yield([3]) -> expect PartialReleased([2, 3])
                write_frame(
                    &mut stream,
                    &ServerMsg::Yield {
                        lease_id: "lease-width".into(),
                        deadline_ms: 2_000,
                        reason: "peer_arrived".into(),
                        gpu_indices: vec![3],
                        gpu_uuids: vec!["GPU-3".into()],
                    },
                )
                .unwrap();
                let partial: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
                assert_eq!(
                    partial,
                    ClientMsg::PartialReleased {
                        lease_id: "lease-width".into(),
                        released_gpu_uuids: vec!["GPU-2".into(), "GPU-3".into()],
                        released_gpu_indices: vec![2, 3],
                        vram_bytes_remaining: 0,
                    }
                );

                // 2. ExpandAvailable([2, 3])
                write_frame(
                    &mut stream,
                    &ServerMsg::ExpandAvailable {
                        lease_id: "lease-width".into(),
                        gpu_uuids: vec!["GPU-2".into(), "GPU-3".into()],
                        gpu_indices: vec![2, 3],
                        vram_cap_bytes: 94 << 30,
                    },
                )
                .unwrap();
                let _ = done_rx.recv_timeout(Duration::from_secs(5));
            });

            struct WidthHooks {
                expand_avail_tx: mpsc::Sender<(String, Vec<u32>, u64)>,
            }
            impl ArbiterHooks for WidthHooks {
                fn runtime_status(&self) -> ArbiterRuntimeStatus {
                    ArbiterRuntimeStatus::default()
                }
                fn on_yield(&self, _: &str, _: u64, _: &str) -> YieldReleaseOutcome {
                    YieldReleaseOutcome::default()
                }
                fn on_partial_yield(
                    &self,
                    _lease_id: &str,
                    _deadline_ms: u64,
                    _reason: &str,
                    gpu_indices: &[u32],
                    _gpu_uuids: &[String],
                ) -> PartialYieldOutcome {
                    assert_eq!(gpu_indices, &[3]);
                    PartialYieldOutcome {
                        active_matched: true,
                        full_release: false,
                        resumable: true,
                        released_gpu_indices: vec![2, 3],
                        released_gpu_uuids: vec!["GPU-2".into(), "GPU-3".into()],
                        vram_bytes_remaining: 0,
                        all_workers_exited: true,
                    }
                }
                fn on_expand_available(
                    &self,
                    lease_id: &str,
                    gpu_indices: &[u32],
                    _gpu_uuids: &[String],
                    vram_cap_bytes: u64,
                ) {
                    let _ = self.expand_avail_tx.send((
                        lease_id.to_owned(),
                        gpu_indices.to_vec(),
                        vram_cap_bytes,
                    ));
                }
                fn on_idle_vram_release(&self) -> Option<(Option<String>, u64)> {
                    None
                }
                fn on_park_now(&self, _: &str) -> bool {
                    true
                }
            }

            let (ea_tx, ea_rx) = mpsc::channel();
            let hooks = Arc::new(WidthHooks {
                expand_avail_tx: ea_tx,
            });
            let client = ArbiterClient::connect(ArbiterClientConfig::new(&sock), hooks).unwrap();
            let grant = client
                .acquire_lease(
                    LeaseRequest {
                        min_vram_bytes: 6 << 30,
                        ideal_vram_bytes: 40 << 30,
                        gpu_count: 4,
                        min_gpus: Some(1),
                        ideal_gpus: Some(4),
                        priority: LeasePriority::Regular,
                    },
                    &CancelHandle::new(),
                )
                .unwrap();
            assert_eq!(grant.gpu_indices, vec![0, 1, 2, 3]);

            assert_eq!(
                ea_rx.recv_timeout(Duration::from_secs(3)).unwrap(),
                ("lease-width".into(), vec![2, 3], 94 << 30)
            );
            let _ = done_tx.send(());

            client.stop();
            srv.join().unwrap();
        }

        /// When `idle_exit_timeout` triggers `perform_park_drain_and_notify`, sends full
        /// `ClientMsg::Release`, and then defers (`on_park_now` returns `false`), any previously
        /// withheld `PendingReleaseKind::PartialReleased` MUST be cleared and ZERO stale
        /// `ClientMsg::PartialReleased` frame may ever be emitted afterward.
        #[test]
        fn idle_exit_timeout_deferral_clears_stale_pending_partial_release_and_never_emits_stale_frame() {
            let dir = tempfile::tempdir().unwrap();
            let sock = dir.path().join("arbiter-idle-defer-stale-partial.sock");
            let listener = UnixListener::bind(&sock).unwrap();

            let (heard_tx, heard_rx) = mpsc::channel::<ClientMsg>();
            let (yield_tx, yield_rx) = mpsc::channel::<()>();
            let (done_tx, done_rx) = mpsc::channel::<()>();

            let srv = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                let _: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
                write_frame(
                    &mut stream,
                    &ServerMsg::Welcome {
                        protocol_version: 1,
                        server_version: "mock/idle-defer".into(),
                        heartbeat_interval_ms: 80,
                        vram_share_bytes: None,
                        gpus: vec![],
                    },
                )
                .unwrap();
                let req_id = match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                    ClientMsg::AcquireLease { request_id, .. } => request_id,
                    other => panic!("expected AcquireLease, got {other:?}"),
                };
                write_frame(
                    &mut stream,
                    &ServerMsg::Grant {
                        request_id: req_id,
                        lease_id: "lease-idle-defer".into(),
                        gpu_indices: vec![0, 1],
                        vram_cap_bytes: 24 << 30,
                        time_slice_ms: 15_000,
                    },
                )
                .unwrap();
                yield_rx.recv_timeout(Duration::from_secs(5)).unwrap();
                write_frame(
                    &mut stream,
                    &ServerMsg::Yield {
                        lease_id: "lease-idle-defer".into(),
                        deadline_ms: 5_000,
                        reason: "partial_before_idle_exit".into(),
                        gpu_indices: vec![1],
                        gpu_uuids: vec!["GPU-1".into()],
                    },
                )
                .unwrap();

                stream
                    .set_read_timeout(Some(Duration::from_millis(40)))
                    .unwrap();
                loop {
                    if done_rx.try_recv().is_ok() {
                        break;
                    }
                    match read_frame::<_, ClientMsg>(&mut stream) {
                        Ok(Some(msg)) => {
                            let _ = heard_tx.send(msg);
                        }
                        Ok(None) => break,
                        Err(e)
                            if matches!(
                                e.kind(),
                                io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                            ) =>
                        {
                            continue;
                        }
                        Err(_) => break,
                    }
                }
            });

            struct IdleDeferHooks {
                active_lease: Mutex<Option<String>>,
                idle_ready: std::sync::atomic::AtomicBool,
                partial_entered: mpsc::Sender<()>,
                deferred: std::sync::atomic::AtomicBool,
            }
            impl ArbiterHooks for IdleDeferHooks {
                fn runtime_status(&self) -> ArbiterRuntimeStatus {
                    let ready = self.idle_ready.load(Ordering::Acquire);
                    ArbiterRuntimeStatus {
                        active_lease_id: self.active_lease.lock().unwrap().clone(),
                        idle_duration: if ready {
                            Duration::from_secs(5)
                        } else {
                            Duration::ZERO
                        },
                        idle_episode: 1,
                        vram_bytes_used: 0,
                        has_active_or_waiting_work: !ready,
                    }
                }
                fn on_lease_granted(&self, grant: &LeaseGrant) {
                    *self.active_lease.lock().unwrap() = Some(grant.lease_id.clone());
                }
                fn on_partial_yield(
                    &self,
                    _lease_id: &str,
                    _deadline_ms: u64,
                    _reason: &str,
                    gpu_indices: &[u32],
                    gpu_uuids: &[String],
                ) -> PartialYieldOutcome {
                    let _ = self.partial_entered.send(());
                    PartialYieldOutcome {
                        active_matched: true,
                        full_release: false,
                        resumable: false,
                        released_gpu_indices: gpu_indices.to_vec(),
                        released_gpu_uuids: gpu_uuids.to_vec(),
                        vram_bytes_remaining: 0,
                        all_workers_exited: false,
                    }
                }
                fn on_yield(
                    &self,
                    lease_id: &str,
                    _deadline_ms: u64,
                    _reason: &str,
                ) -> YieldReleaseOutcome {
                    let mut guard = self.active_lease.lock().unwrap();
                    let matched = guard.as_deref() == Some(lease_id);
                    if matched {
                        *guard = None;
                    }
                    YieldReleaseOutcome {
                        active_matched: matched,
                        resumable: false,
                        vram_bytes_remaining: 0,
                        all_workers_exited: true,
                    }
                }
                fn try_complete_pending_partial_release(
                    &self,
                    lease_id: &str,
                    _released_gpu_indices: &[u32],
                ) -> PendingReleaseCompletion {
                    if self.active_lease.lock().unwrap().as_deref() == Some(lease_id) {
                        PendingReleaseCompletion::StillBlocked
                    } else {
                        PendingReleaseCompletion::Superseded
                    }
                }
                fn on_idle_vram_release(&self) -> Option<(Option<String>, u64)> {
                    None
                }
                fn on_park_now(&self, reason: &str) -> bool {
                    if reason == "idle_exit_timeout" {
                        self.deferred.store(true, Ordering::Release);
                        return false;
                    }
                    true
                }
            }

            let (partial_tx, partial_rx) = mpsc::channel();
            let hooks = Arc::new(IdleDeferHooks {
                active_lease: Mutex::new(None),
                idle_ready: std::sync::atomic::AtomicBool::new(false),
                partial_entered: partial_tx,
                deferred: std::sync::atomic::AtomicBool::new(false),
            });
            let mut cfg = ArbiterClientConfig::new(&sock);
            cfg.idle_exit = Some(Duration::from_millis(60));
            let client = ArbiterClient::connect(cfg, hooks.clone()).unwrap();
            let grant = client
                .acquire_lease(
                    LeaseRequest {
                        min_vram_bytes: 4 << 30,
                        ideal_vram_bytes: 8 << 30,
                        gpu_count: 2,
                        min_gpus: Some(1),
                        ideal_gpus: Some(2),
                        priority: LeasePriority::Regular,
                    },
                    &CancelHandle::new(),
                )
                .unwrap();
            assert_eq!(grant.lease_id, "lease-idle-defer");

            // Trigger partial yield -> installs PendingReleaseKind::PartialReleased([1]).
            yield_tx.send(()).unwrap();
            partial_rx.recv_timeout(Duration::from_secs(3)).unwrap();
            std::thread::sleep(Duration::from_millis(40));

            // Allow idle_exit_timeout to fire -> sends full ClientMsg::Release, then defers!
            hooks.idle_ready.store(true, Ordering::Release);
            client.notify_idle_changed();

            let mut saw_release = false;
            let deadline = Instant::now() + Duration::from_secs(3);
            while Instant::now() < deadline {
                if let Ok(msg) = heard_rx.recv_timeout(Duration::from_millis(40)) {
                    match msg {
                        ClientMsg::Release { lease_id, .. } => {
                            assert_eq!(lease_id, "lease-idle-defer");
                            saw_release = true;
                            break;
                        }
                        ClientMsg::PartialReleased { .. } => {
                            panic!("unexpected PartialReleased before Release: {msg:?}");
                        }
                        _ => {}
                    }
                }
            }
            assert!(saw_release, "expected full ClientMsg::Release on idle_exit_timeout");

            // Wait for deferral and several heartbeat/recheck cycles: ZERO stale PartialReleased!
            let post_deadline = Instant::now() + Duration::from_millis(300);
            while Instant::now() < post_deadline {
                if let Ok(msg) = heard_rx.recv_timeout(Duration::from_millis(30)) {
                    assert!(
                        !matches!(msg, ClientMsg::PartialReleased { .. }),
                        "stale ClientMsg::PartialReleased MUST NEVER follow full Release: {msg:?}"
                    );
                }
            }
            assert!(hooks.deferred.load(Ordering::Acquire));

            let _ = done_tx.send(());
            client.stop();
            srv.join().unwrap();
        }

        /// If a second partial `ServerMsg::Yield` completes immediately (`all_workers_exited = true`)
        /// while an earlier `PendingReleaseKind::PartialReleased` for the same `(conn_gen, lease_id)`
        /// is still pending (because the stuck worker exited just before the second yield finished),
        /// `ArbiterClient` MUST commit and merge BOTH ordinal sets into one `ClientMsg::PartialReleased`
        /// and clear `pending_release`.
        #[test]
        fn overlapping_partial_yield_merges_prior_pending_partial_release_on_immediate_completion() {
            let dir = tempfile::tempdir().unwrap();
            let sock = dir.path().join("arbiter-overlap-partial-race.sock");
            let listener = UnixListener::bind(&sock).unwrap();

            let (heard_tx, heard_rx) = mpsc::channel::<ClientMsg>();
            let (done_tx, done_rx) = mpsc::channel::<()>();

            let srv = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                let _: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
                write_frame(
                    &mut stream,
                    &ServerMsg::Welcome {
                        protocol_version: 1,
                        server_version: "mock/overlap".into(),
                        heartbeat_interval_ms: 60_000,
                        vram_share_bytes: None,
                        gpus: vec![],
                    },
                )
                .unwrap();
                let req_id = match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                    ClientMsg::AcquireLease { request_id, .. } => request_id,
                    other => panic!("expected AcquireLease, got {other:?}"),
                };
                write_frame(
                    &mut stream,
                    &ServerMsg::Grant {
                        request_id: req_id,
                        lease_id: "lease-race".into(),
                        gpu_indices: vec![0, 1, 2, 3],
                        vram_cap_bytes: 24 << 30,
                        time_slice_ms: 15_000,
                    },
                )
                .unwrap();
                // Send two back-to-back partial yields: first withholds [2, 3], second succeeds
                // immediately on [1] -> must emit ONE merged PartialReleased([1, 2, 3]).
                write_frame(
                    &mut stream,
                    &ServerMsg::Yield {
                        lease_id: "lease-race".into(),
                        deadline_ms: 5_000,
                        reason: "y1".into(),
                        gpu_indices: vec![2, 3],
                        gpu_uuids: vec!["GPU-2".into(), "GPU-3".into()],
                    },
                )
                .unwrap();
                write_frame(
                    &mut stream,
                    &ServerMsg::Yield {
                        lease_id: "lease-race".into(),
                        deadline_ms: 5_000,
                        reason: "y2".into(),
                        gpu_indices: vec![1],
                        gpu_uuids: vec!["GPU-1".into()],
                    },
                )
                .unwrap();

                stream
                    .set_read_timeout(Some(Duration::from_millis(50)))
                    .unwrap();
                loop {
                    if done_rx.try_recv().is_ok() {
                        break;
                    }
                    match read_frame::<_, ClientMsg>(&mut stream) {
                        Ok(Some(ClientMsg::Heartbeat { .. })) => continue,
                        Ok(Some(msg)) => {
                            let _ = heard_tx.send(msg);
                        }
                        Ok(None) => break,
                        Err(e)
                            if matches!(
                                e.kind(),
                                io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                            ) =>
                        {
                            continue;
                        }
                        Err(_) => break,
                    }
                }
            });

            struct OverlapRaceHooks {
                call_seq: AtomicU64,
                committed_prior: Mutex<Vec<Vec<u32>>>,
            }
            impl ArbiterHooks for OverlapRaceHooks {
                fn runtime_status(&self) -> ArbiterRuntimeStatus {
                    ArbiterRuntimeStatus::default()
                }
                fn on_yield(&self, _: &str, _: u64, _: &str) -> YieldReleaseOutcome {
                    YieldReleaseOutcome::default()
                }
                fn on_partial_yield(
                    &self,
                    _lease_id: &str,
                    _deadline_ms: u64,
                    _reason: &str,
                    gpu_indices: &[u32],
                    gpu_uuids: &[String],
                ) -> PartialYieldOutcome {
                    let seq = self.call_seq.fetch_add(1, Ordering::AcqRel);
                    PartialYieldOutcome {
                        active_matched: true,
                        full_release: false,
                        resumable: false,
                        released_gpu_indices: gpu_indices.to_vec(),
                        released_gpu_uuids: gpu_uuids.to_vec(),
                        vram_bytes_remaining: 0,
                        all_workers_exited: seq >= 1,
                    }
                }
                fn try_complete_pending_partial_release(
                    &self,
                    _lease_id: &str,
                    released_gpu_indices: &[u32],
                ) -> PendingReleaseCompletion {
                    self.committed_prior
                        .lock()
                        .unwrap()
                        .push(released_gpu_indices.to_vec());
                    PendingReleaseCompletion::Ready {
                        vram_bytes_remaining: 0,
                    }
                }
                fn on_idle_vram_release(&self) -> Option<(Option<String>, u64)> {
                    None
                }
                fn on_park_now(&self, _: &str) -> bool {
                    true
                }
            }

            let hooks = Arc::new(OverlapRaceHooks {
                call_seq: AtomicU64::new(0),
                committed_prior: Mutex::new(Vec::new()),
            });
            let client =
                ArbiterClient::connect(ArbiterClientConfig::new(&sock), hooks.clone()).unwrap();
            let _ = client
                .acquire_lease(
                    LeaseRequest {
                        min_vram_bytes: 4 << 30,
                        ideal_vram_bytes: 8 << 30,
                        gpu_count: 4,
                        min_gpus: Some(1),
                        ideal_gpus: Some(4),
                        priority: LeasePriority::Regular,
                    },
                    &CancelHandle::new(),
                )
                .unwrap();

            let msg = heard_rx
                .recv_timeout(Duration::from_secs(3))
                .expect("expected merged PartialReleased");
            assert_eq!(
                msg,
                ClientMsg::PartialReleased {
                    lease_id: "lease-race".into(),
                    released_gpu_uuids: vec!["GPU-1".into(), "GPU-2".into(), "GPU-3".into()],
                    released_gpu_indices: vec![1, 2, 3],
                    vram_bytes_remaining: 0,
                }
            );
            assert_eq!(*hooks.committed_prior.lock().unwrap(), vec![vec![2, 3]]);

            let _ = done_tx.send(());
            client.stop();
            srv.join().unwrap();
        }

        #[test]
        fn uds_roundtrip_hello_vram_shrink_and_expand_vram() {
            let dir = tempfile::tempdir().unwrap();
            let sock = dir.path().join("arbiter-live-vram-shrink.sock");
            let listener = UnixListener::bind(&sock).unwrap();
            let (done_tx, done_rx) = mpsc::channel::<()>();

            let srv = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                let hello: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
                assert!(
                    matches!(
                        hello,
                        ClientMsg::Hello {
                            protocol_version: 1,
                            lease_scoped_workers: true,
                            supports_expand: true,
                            supports_partial_yield: true,
                            supports_vram_shrink: true,
                            ..
                        }
                    ),
                    "Hello must advertise lease_scoped_workers=true, supports_expand=true, supports_partial_yield=true & supports_vram_shrink=true, got {hello:?}"
                );
                write_frame(
                    &mut stream,
                    &ServerMsg::Welcome {
                        protocol_version: 1,
                        server_version: "arbiter/vram".into(),
                        heartbeat_interval_ms: 60_000,
                        vram_share_bytes: Some(24 << 30),
                        gpus: vec![],
                    },
                )
                .unwrap();

                let acq: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
                let req_id = match acq {
                    ClientMsg::AcquireLease { request_id, .. } => request_id,
                    other => panic!("expected AcquireLease, got {other:?}"),
                };
                write_frame(
                    &mut stream,
                    &ServerMsg::Grant {
                        request_id: req_id,
                        lease_id: "lease-vram".into(),
                        gpu_indices: vec![0],
                        vram_cap_bytes: 94 << 30,
                        time_slice_ms: 15_000,
                    },
                )
                .unwrap();

                write_frame(
                    &mut stream,
                    &ServerMsg::ShrinkVram {
                        lease_id: "lease-vram".into(),
                        target_vram_cap_bytes: 47 << 30,
                        deadline_ms: 2_000,
                        reason: "elastic_vram_fair_share".into(),
                        gpu_indices: vec![0],
                        gpu_uuids: vec!["GPU-0".into()],
                    },
                )
                .unwrap();
                let shrunk: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
                assert_eq!(
                    shrunk,
                    ClientMsg::VramShrunk {
                        lease_id: "lease-vram".into(),
                        vram_cap_bytes: 47 << 30,
                        gpu_indices: vec![0],
                        gpu_uuids: vec!["GPU-0".into()],
                    }
                );

                write_frame(
                    &mut stream,
                    &ServerMsg::ExpandVram {
                        lease_id: "lease-vram".into(),
                        new_vram_cap_bytes: 94 << 30,
                        gpu_indices: vec![0],
                        gpu_uuids: vec!["GPU-0".into()],
                    },
                )
                .unwrap();
                let _ = done_rx.recv_timeout(Duration::from_secs(5));
            });

            struct ShrinkHooks {
                shrink_tx: mpsc::Sender<(u64, String, u64, Vec<u32>, Vec<String>)>,
                expand_vram_tx: mpsc::Sender<(String, u64, Vec<u32>)>,
            }
            impl ArbiterHooks for ShrinkHooks {
                fn runtime_status(&self) -> ArbiterRuntimeStatus {
                    ArbiterRuntimeStatus::default()
                }
                fn on_yield(&self, _: &str, _: u64, _: &str) -> YieldReleaseOutcome {
                    YieldReleaseOutcome::default()
                }
                fn on_shrink_vram(
                    &self,
                    conn_gen: u64,
                    lease_id: &str,
                    target_vram_cap_bytes: u64,
                    _deadline_ms: u64,
                    _reason: &str,
                    gpu_indices: &[u32],
                    gpu_uuids: &[String],
                ) {
                    let _ = self.shrink_tx.send((
                        conn_gen,
                        lease_id.to_owned(),
                        target_vram_cap_bytes,
                        gpu_indices.to_vec(),
                        gpu_uuids.to_vec(),
                    ));
                }
                fn on_expand_vram(
                    &self,
                    lease_id: &str,
                    new_vram_cap_bytes: u64,
                    gpu_indices: &[u32],
                    _gpu_uuids: &[String],
                ) {
                    let _ = self.expand_vram_tx.send((
                        lease_id.to_owned(),
                        new_vram_cap_bytes,
                        gpu_indices.to_vec(),
                    ));
                }
                fn on_idle_vram_release(&self) -> Option<(Option<String>, u64)> {
                    None
                }
                fn on_park_now(&self, _: &str) -> bool {
                    true
                }
            }

            let (sh_tx, sh_rx) = mpsc::channel();
            let (ev_tx, ev_rx) = mpsc::channel();
            let hooks = Arc::new(ShrinkHooks {
                shrink_tx: sh_tx,
                expand_vram_tx: ev_tx,
            });
            let client = ArbiterClient::connect(ArbiterClientConfig::new(&sock), hooks).unwrap();
            let grant = client
                .acquire_lease(
                    LeaseRequest {
                        min_vram_bytes: 6 << 30,
                        ideal_vram_bytes: 40 << 30,
                        gpu_count: 1,
                        min_gpus: Some(1),
                        ideal_gpus: Some(1),
                        priority: LeasePriority::Regular,
                    },
                    &CancelHandle::new(),
                )
                .unwrap();
            assert_eq!(grant.gpu_indices, vec![0]);

            let (conn_gen, lid, target, idxs, uuids) =
                sh_rx.recv_timeout(Duration::from_secs(3)).unwrap();
            assert_eq!(
                (lid.as_str(), target, idxs.as_slice()),
                ("lease-vram", 47 << 30, &[0][..])
            );
            assert!(client.send_vram_shrunk(conn_gen, lid, target, idxs, uuids));
            assert_eq!(
                ev_rx.recv_timeout(Duration::from_secs(3)).unwrap(),
                ("lease-vram".into(), 94 << 30, vec![0])
            );
            let _ = done_tx.send(());

            client.stop();
            srv.join().unwrap();
        }
    }
}
