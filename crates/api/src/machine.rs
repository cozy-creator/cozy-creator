//! The machine API (design/machine-http-api.md): HTTP + JSON on the machine's one pinned-TLS port,
//! every request carrying `authorization: Cozy-Cap <token>`. Live state and run events are SSE;
//! files move by ranged `PUT`/`GET`. Refusals are [`crate::error::Envelope`]. Unknown fields
//! are ignored, and clients skip SSE events they do not know.
pub use crate::node_status::{NODE_PROTOCOL_VERSION, NodePhase, NodeStatus, PeerTier, node_cap};
pub use executor_api::TensorFSOptions;
use executor_api::base64_bytes;
use serde::{Deserialize, Serialize};

pub mod capability;
pub mod pair;
pub use pair::{
    PairClaimRequest, PairClaimResponse, PairOfferRequest, PairOfferResponse, PairingToken,
};

/// A dev update installs only these fixed Cargo products. No caller-supplied build commands.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DevTarget {
    Engine,
    Strassen,
    Both,
}

pub const DEV_SOURCE: &str = "cozy-source.zip";
pub const DEV_SOURCE_LIMIT: u64 = 64 << 20;
/// What Cargo builds the workspace with. A checkout from before it has none.
pub const DEV_BUILD_SETTINGS: &str = ".cargo/config.toml";

/// The inputs to the two worker products. Web sources, model fixtures, local
/// configuration, arbitrary documents and build output never belong in a ZIP.
pub fn dev_source_file(name: &str) -> bool {
    if name == DEV_BUILD_SETTINGS {
        return true;
    }
    if name.contains(['\\', ':']) || name.chars().any(char::is_control)
        || name.split('/').any(|p| p.is_empty() || p.starts_with('.') || p.ends_with(['.', ' '])
            || matches!(p, "target" | "node_modules" | "dist" | "__pycache__"))
    {
        return false;
    }
    if matches!(name, "Cargo.toml" | "Cargo.lock" | "rust-toolchain.toml"
        | "TOOLCHAIN-PINS.toml" | "kernel-pins.toml"
        | "crates/cli/skills/cozy/SKILL.md" | "crates/cozy-runtime/src/machine/update/dev-toolchain.sh"
        | "crates/project-mount/helper/LICENSE.securefs.md" | "crates/project-mount/helper/NOTICE.md"
        | "crates/project-mount/helper/manifest.json" | "crates/project-mount/helper/licenses/sources.json"
        | "crates/strassen-kernels/csrc/include/strassen_kernels_abi.h"
        | "crates/strassen-kernels/UPSTREAM-PINS.toml"
        | "crates/strassen-kernels/TOOLCHAIN-PINS.toml" | "crates/strassen-kernels/kernel-pins.toml"
        | "crates/strassen-kernels/CMakeLists.txt" | "crates/strassen-kernels/CMakePresets.json"
        | "crates/tensorfs-tools/keeps.json" | "crates/tensorfs/spec/selection.json"
        | "scripts/ci/kernel-spill-allowlist.txt")
    {
        return true;
    }
    if name.starts_with("crates/strassen-kernels/cmake/") && name.ends_with(".cmake") {
        return true;
    }
    if name.starts_with("crates/project-mount/helper/licenses/") && name.ends_with(".txt") {
        return true;
    }
    if name.ends_with(".json") {
        return ["crates/tensorfs-tools/converters/", "crates/tensorfs-tools/families/",
            "crates/tensorfs-tools/orders/", "crates/tensorfs-tools/src/import/"].iter().any(|root| name.starts_with(root));
    }
    (name.starts_with("crates/") || name.starts_with("vendor/"))
        && (name.ends_with("/Cargo.toml") || name.rsplit_once('.').is_some_and(|(_, ext)|
            matches!(ext, "rs" | "cu" | "cuh" | "c" | "cpp" | "h" | "hpp" | "metal" | "wit" | "cmake")))
}

/// The one DNS name every machine's self-signed leaf carries; clients pin the leaf itself.
pub const SERVER_NAME: &str = "cozy-worker";

/// An authenticated local controller's protected execution storage. Only the NEW
/// `/v1/local-private/{project_id}` namespace interprets this descriptor; it is never
/// an ignored optional privacy switch on the ordinary machine endpoints.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LocalPrivateStorage {
    pub project_id: String,
    pub generation: u64,
    pub view_root: std::path::PathBuf,
    /// An unencrypted project's storage: its executors take the ordinary transport, as any
    /// Runtime speaks it. Absent, an encrypted view's executors need the protected one.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub ordinary: bool,
}

pub const LOCAL_PRIVATE_PREFIX: &str = "/v1/local-private";
pub const LOCAL_PRIVATE_DESCRIPTOR: &str = "cozy-local-private-storage";
pub const LOCAL_PRIVATE_TOKEN: &str = "cozy-local-private-token";
pub const LOCAL_PRIVATE_MARKER: &str = ".vault-local-execution.json";
/// The computer a request comes from, as it names itself (its host name): what Status says sent each run (`Queued::client`, cl-1193).
pub const CLIENT: &str = "cozy-client";

/// A project's machine area in its own storage (`DIR`): the engine's state for the project's runs.
/// Its journal, results and objects are the project's. What `rebuildable` names the engine makes
/// again on next use, so a storage conversion leaves it out.
pub mod project_area {
    pub const DIR: &str = ".vault-machine";
    /// Each executor's working root.
    pub const EXECUTORS: &str = "executors";
    /// A launch's home, compiled kernels and JIT scope.
    pub const HOME: &str = "home";
    pub const KERNELS: &str = "kernels";
    pub const JIT: &str = "jit";
    /// Where child tools are pointed: temporary files and XDG folders.
    pub const TMP: &str = "tmp";
    pub const CONFIG: &str = "config";
    pub const DATA: &str = "data";
    pub const STATE: &str = "state";
    pub const CACHE: &str = "cache";

    /// Whether `name`, an entry of the area, is one the engine recreates when it is gone
    /// (including legacy Python-era `.vault-machine` entries skipped during vault conversion).
    pub fn rebuildable(name: &str) -> bool {
        // Legacy Python-era entries kept private so pre-v1 vault conversion still skips them.
        const GENERATIONS: &str = "generations";
        const EDITABLE: &str = "editable";
        const UV_CACHE: &str = "uv-cache";
        const UV_TOOLS: &str = "uv-tools";
        const PYTHON: &str = "python";
        const BYTECODE: &str = "bytecode";
        const MATPLOTLIB: &str = "matplotlib";
        const TORCH_BASE: &str = "torch-";
        const TORCH_STAGING: &str = ".torch.partial";
        const REBUILT: [&str; 16] = [
            GENERATIONS,
            EDITABLE,
            EXECUTORS,
            HOME,
            KERNELS,
            JIT,
            TMP,
            UV_CACHE,
            UV_TOOLS,
            PYTHON,
            CONFIG,
            DATA,
            STATE,
            CACHE,
            BYTECODE,
            MATPLOTLIB,
        ];
        REBUILT.contains(&name)
            || name == TORCH_STAGING
            || name
                .strip_prefix(TORCH_BASE)
                .is_some_and(|version| !version.is_empty())
    }
}

/// The strict project-owned execution contract. Older partial-private endpoints are not substitutes.
pub const PROJECT_EXECUTION_PREFIX: &str = "/v1/project-execution";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectExecutionCapabilities {
    pub protected_journal: bool,
    pub protected_objects_and_scratch: bool,
    /// Reserved broader sandbox capability; managed-storage readiness does not require it.
    #[serde(default)]
    pub filesystem_write_confinement: bool,
    pub quiescent_seal: bool,
}

impl ProjectExecutionCapabilities {
    pub fn ready(&self) -> bool {
        self.protected_journal && self.protected_objects_and_scratch && self.quiescent_seal
    }
}

/// A proof file written only INSIDE the live encrypted mount. Its random token is sent
/// as a private authentication header, never as RunSpec, URL, log or global journal data.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LocalPrivateMarker {
    pub format_version: u32,
    pub storage: LocalPrivateStorage,
    pub token: String,
}

impl std::fmt::Debug for LocalPrivateMarker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LocalPrivateMarker")
            .field("format_version", &self.format_version)
            .field("storage", &self.storage)
            .field("token", &"[REDACTED]")
            .finish()
    }
}

/// Routes, as axum templates.
pub mod path {
    /// Verified local encrypted-project namespace; forwards GET/POST/PUT to existing data routes.
    pub const LOCAL_PRIVATE: &str = "/v1/local-private/{project_id}/{*rest}";
    pub const PROJECT_EXECUTION: &str = "/v1/project-execution/{project_id}/{*rest}";
    /// Close only this project's idle local execution namespace before unmount.
    pub const PRIVATE_CLOSE: &str = "/v1/project-execution/{project_id}/close";
    /// `GET` with no credential: 204 while the machine serves.
    pub const HEALTH: &str = "/v1/health";
    /// `GET`: one JSON [`super::StatusFrame`]; SSE `status` frames with `Accept: text/event-stream`.
    pub const STATUS: &str = "/v1/status";
    /// `GET`: every package served by this machine's runtime registry ([`crate::registry::Registry`], `cr-426`).
    pub const PACKAGES: &str = "/v1/packages";
    /// `POST`: renews a rental's idle deadline; answers the frame.
    pub const KEEPALIVE: &str = "/v1/keepalive";
    /// `POST`: halts speculative load-ahead and terminates idle GPU executors/daemons without
    /// restarting the machine or disturbing active foreground runs (`ev-025`).
    pub const EVICT: &str = "/v1/evict";
    /// `GET`: owner-only deterministic replay report over `Engine::NodeScheduler`'s WAL (`cl-1443`).
    pub const SCHEDULER_REPLAY: &str = "/v1/scheduler/replay";
    /// `POST` by this computer's controller: a project whose folder is gone (cl-1031). Every record of it here goes, as a lock's
    /// does, at once or as the last of its runs here ends: 204. 409 while a folder still holds it.
    pub const PROJECT_GONE: &str = "/v1/project-gone/{project_id}";
    /// `POST` a [`super::ViewGone`] by this computer's controller: what a lock that couldn't reach this machine owes it (cl-1064).
    /// The project's runs in that vault view are cancelled and its records retired, as a lock's close would have. 204 once none is left.
    pub const PROJECT_GONE_AT: &str = "/v1/project-gone";
    /// `POST` a [`super::RunRequest`] of [`super::RunKind::Update`], the one request a controller of
    /// another release sends; `GET` a [`super::RunList`], `?before=<number>&limit=`.
    pub const RUNS: &str = "/v1/runs";
    /// `POST` a [`super::RunBatch`]: work, admitted as one.
    pub const RUNS_BATCH: &str = "/v1/runs/batch";
    /// `GET`: SSE of the run's [`super::RunEvent`]s after `Last-Event-ID`.
    pub const EVENTS: &str = "/v1/runs/{id}/events";
    /// Held open by who asks more after run `id`: between those asks of one project their GPU stays free of less urgent work (cl-1950).
    pub const HOLD: &str = "/v1/runs/{id}/hold";
    /// `POST`: cancels the run; answers its [`super::RunState`].
    pub const CANCEL: &str = "/v1/runs/{id}/cancel";
    /// `DELETE`: immediately purges all artifacts, blobs, staging/scratch, and journal rows for terminal run `{id}`.
    pub const RUN_ARTIFACTS: &str = "/v1/runs/{id}/artifacts";
    /// `POST`: creates or extends a lease on a retained remote artifact (`REMOTE_ARTIFACTS_V1`).
    pub const ARTIFACTS_LEASE: &str = "/v1/artifacts/lease";
    /// `DELETE`: explicitly releases a remote artifact lease early, unlinking its bytes when zero active leases remain.
    pub const ARTIFACT_LEASE: &str = "/v1/artifacts/lease/{id}";
    /// `POST`: marks run outputs as durably saved on the client so disk-pressure reclaim may evict them (never unsaved outputs).
    pub const OUTPUTS_SAVED: &str = "/v1/outputs/saved";
    /// `POST`: unlocks or initializes an encrypted worker vault scope (`project:<opaque_id>` or `scratch:<opaque_id>`).
    pub const VAULT_SCOPE_UNLOCK: &str = "/v1/vault-scopes/{scope}/unlock";
    /// `POST`: locks an encrypted worker vault scope, flushing `journal.sealed`, dropping SQLite, and zeroizing RAM keys.
    pub const VAULT_SCOPE_LOCK: &str = "/v1/vault-scopes/{scope}/lock";
    /// `GET` with `Range` and `If-Match`; `?index=&member=`.
    pub const OUTPUT: &str = "/v1/runs/{id}/outputs/{output}";
    /// `GET`: the run's newest preview (cr-282), `ETag: "p<n>"`, its step in `Cozy-Preview-Step`; 204
    /// while it has none. Each ask makes the run's executor make them for a while.
    pub const PREVIEW: &str = "/v1/runs/{id}/preview";
    /// `GET` with `?tail=`.
    pub const LOG: &str = "/v1/logs/{name}";
    /// `PUT` with `Content-Range`; `GET` as SSE, what its upload holds; `{digest}` is `sha256:<hex>`.
    pub const OBJECT: &str = "/v1/objects/{digest}";
    /// `POST` a [`super::HeldRequest`]: what the machine holds of many objects, in one request.
    pub const OBJECTS_HELD: &str = "/v1/objects/held";
    /// `PUT` many whole objects in one body ([`super::OBJECTS_TYPE`]), each written as `PUT /v1/objects/{digest}` writes a whole
    /// one; answers a [`super::HeldAnswer`] in their order (cl-1123).
    pub const OBJECTS: &str = "/v1/objects";
    /// `PUT` an [`super::Upcoming`]: the jobs the caller expects to send here, nearest first (cl-967).
    pub const UPCOMING: &str = "/v1/upcoming";
    /// `PUT` a [`super::Prepare`]: what the caller expects demand for here, with no job yet (cl-967).
    pub const PREPARE: &str = "/v1/prepare";
    /// Remove one repository's locally cached model copies; never changes its origin.
    pub const MODELS_REMOVE: &str = "/v1/models/remove";
    /// `GET` as SSE: `gpus` events, a [`super::GpuUse`] each second while the caller stays, its GPUs read only then (cl-1100).
    pub const GPUS: &str = "/v1/gpus";
    /// `POST` by this machine's owner: mints a short-lived single-use pairing token (`cozy-pair://v1/...`).
    pub const PAIR_OFFER: &str = "/v1/pair/offer";
    /// `POST` unauthenticated over pinned TLS: redeems a single-use pairing token with ML-DSA-65 proof of possession.
    pub const PAIR_CLAIM: &str = "/v1/pair/claim";
    /// `POST` with a peer's machine-scope cap: removes the caller's own key from this machine's `peers.json`.
    pub const PAIR_LEAVE: &str = "/v1/pair/leave";
    /// `GET`: list encrypted project vaults held by this machine (`VaultPeer` only).
    pub const VAULTS: &str = "/v1/vaults";
    /// `PUT`/`GET`: store or fetch a vault's encrypted portable keybag (`VaultPeer` only).
    pub const VAULT_KEYBAG: &str = "/v1/vaults/{vault_id}/keybag";
    /// `POST`/`GET`: append or replay encrypted CRDT log envelopes (`?after={seq}`, `VaultPeer` only).
    pub const VAULT_LOG: &str = "/v1/vaults/{vault_id}/log";
    /// Publish a complete replacement snapshot and keybag together for an existing vault.
    pub const VAULT_ROTATE: &str = "/v1/vaults/{vault_id}/rotate";
    /// `POST`: check which opaque ciphertext blob identifiers this vault holds (`VaultPeer` only).
    pub const VAULT_BLOBS_HELD: &str = "/v1/vaults/{vault_id}/blobs/held";
    /// `PUT`/`GET`: upload or download one opaque framed AEAD ciphertext blob (`VaultPeer` only).
    pub const VAULT_BLOB: &str = "/v1/vaults/{vault_id}/blobs/{blob_id}";
    /// `DELETE`: purge retired generation ciphertext (envelopes and blobs) for a vault (`VaultPeer` only).
    pub const VAULT_GENERATION: &str = "/v1/vaults/{vault_id}/generations/{generation}";
}

/// A preview's step, `<position>/<total>` (`path::PREVIEW`).
pub const PREVIEW_STEP: &str = "cozy-preview-step";

/// A project's vault view that a lock ended while this machine didn't answer (cl-1064): the path it was mounted at, new at each unlock.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ViewGone {
    pub project: String,
    pub view: std::path::PathBuf,
}

/// Result of `POST /v1/evict`: counts of idle executors and supervised daemons terminated to
/// release GPU VRAM back to the system while leaving any active foreground runs untouched.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Evicted {
    pub evicted_executors: u32,
    pub evicted_daemons: u32,
    pub active_runs: u32,
}

/// One deterministic state-hash divergence detected during `Engine::NodeScheduler` WAL replay (`cl-1443`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayMismatch {
    pub seq: u64,
    pub expected_state_hash: u64,
    pub actual_state_hash: u64,
    pub detail: String,
}

/// Result of `GET /v1/scheduler/replay`: deterministic replay verification over the active boot (`cl-1443`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchedulerReplayReport {
    pub boot_id: u64,
    pub events_replayed: u64,
    pub final_state_hash: u64,
    pub expected_state_hash: u64,
    pub hash_matches: bool,
    pub mismatches: Vec<ReplayMismatch>,
}

/// Remove all locally cached releases and lanes of one model repository.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct RemoveModel {
    pub model: String,
}

/// Local removal leaves active readers and content shared with other models intact.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct RemovedModel {
    pub model: String,
    pub removed: bool,
    /// Bytes removed from cache object paths, not a measurement of freed filesystem blocks.
    pub cache_bytes_removed: u64,
    /// Candidate bytes kept because they are in use, shared, or could not safely be removed.
    pub retained_bytes: u64,
}

/// `POST /v1/artifacts/lease`: create or extend a pin/lease on a retained artifact (`REMOTE_ARTIFACTS_V1`).
///
/// Leases persist until explicitly released (`DELETE /v1/artifacts/lease/{id}`) or rental teardown;
/// no TTL expiry timer deletes leased artifacts (`expires_at_ms` is `i64::MAX`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ArtifactLeaseRequest {
    /// Existing lease ID to extend; absent creates a new lease.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lease_id: Option<String>,
    /// Content digest (`artifact:sha256:<hex>` or `sha256:<hex>`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub artifact: Option<String>,
    /// Run ID on this machine whose output to lease (optional when `artifact` is already adopted).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    /// Output field name within `run_id`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output: Option<String>,
    /// 1-based list output index, or 0 for a single output.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub index: u32,
    /// Legacy optional TTL field (must be non-zero if supplied; leases do not expire by TTL).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ttl_secs: Option<u64>,
}

/// Response to `POST /v1/artifacts/lease`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactLease {
    pub id: String,
    /// Canonical zero-round-trip artifact handle (`artifact:sha256:<hex>`).
    pub artifact: String,
    /// Raw content digest (`sha256:<hex>`).
    pub digest: String,
    pub length: u64,
    /// Non-expiring lease sentinel (`i64::MAX`; leases persist until explicit release or teardown).
    pub expires_at_ms: i64,
}

/// The header naming the byte ranges of an object the machine holds: `0-1048575,2097152-4194303`
/// (inclusive, as `Content-Range` counts); empty when it holds none.
pub const HELD: &str = "cozy-held";
/// Optional header on `PUT` / `GET` / `HEAD /v1/objects/{digest}` marking an opaque
/// client-sealed `CZVB1` blob (`czvb1`) for zero-knowledge multi-client relay.
pub const SEALED: &str = "cozy-sealed";
/// Canonical value of [`SEALED`] for streaming `CZVB1` client-sealed blobs.
pub const SEALED_CZVB1: &str = "czvb1";
/// Header selecting an isolated encrypted worker vault scope (`project:<opaque_id>` or `scratch:<opaque_id>`).
pub const PROJECT_SCOPE: &str = "cozy-project-scope";

/// One output artifact durably saved by a client with SHA-256 verified (`POST /v1/outputs/saved`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SavedOutputMark {
    /// Content digest (`sha256:<hex>` or raw 64-char hex).
    pub digest: String,
    /// Optional run ID that produced this output.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub run_id: String,
    /// Optional output field name within `run_id`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub output: String,
}

/// `POST /v1/outputs/saved`: records durably saved outputs so disk-pressure reclaim may evict
/// saved outputs, uploaded inputs, and settled workflow intermediates while NEVER evicting
/// unsaved outputs.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SavedOutputsRequest {
    pub outputs: Vec<SavedOutputMark>,
}

/// Response to `POST /v1/outputs/saved`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SavedOutputsResponse {
    pub marked: usize,
}


/// Public lock/unlock status of one encrypted worker vault scope reported in [`StatusFrame`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct VaultScopeStatus {
    pub scope: String,
    pub locked: bool,
}

/// `POST /v1/vault-scopes/{scope}/unlock`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct VaultUnlockRequest {
    /// Standard base64 of the 32-byte scope vault key `K_scope`.
    pub key_b64: String,
}

/// What the lock of a vault scope asks besides: nothing, by default.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct VaultLockRequest {
    /// The caller's runs there that its lock didn't wait for: the machine ends them.
    pub cancel: Vec<String>,
}

/// Response to vault scope lock/unlock endpoints.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct VaultScopeResponse {
    pub scope: String,
    pub locked: bool,
}

/// Marks speculative background transfers (such as prefetch object uploads) so the machine does
/// not reset its rental idle clock on them.
pub const BACKGROUND: &str = "x-cozy-background";

/// Byte ranges `[start, end)`, sorted and apart.
pub type Ranges = Vec<(u64, u64)>;

/// `ranges` as [`HELD`] spells them.
pub fn spell_held(ranges: &[(u64, u64)]) -> String {
    let spelled: Vec<_> = ranges
        .iter()
        .filter(|(start, end)| end > start)
        .map(|(start, end)| format!("{start}-{}", end - 1))
        .collect();
    spelled.join(",")
}

/// A [`HELD`] value as ranges, or None when it is malformed.
pub fn parse_held(value: &str) -> Option<Ranges> {
    let mut ranges: Ranges = vec![];
    for range in value.split(',').map(str::trim).filter(|r| !r.is_empty()) {
        let (first, last) = range.split_once('-')?;
        let (first, last): (u64, u64) = (first.parse().ok()?, last.parse().ok()?);
        if last < first || ranges.last().is_some_and(|(_, end)| first <= *end) {
            return None;
        }
        ranges.push((first, last + 1));
    }
    Some(ranges)
}

/// The bytes `ranges` cover.
pub fn held_bytes(ranges: &[(u64, u64)]) -> u64 {
    ranges
        .iter()
        .map(|(start, end)| end.saturating_sub(*start))
        .sum()
}

/// What of `[0, length)` `ranges` does not cover.
pub fn missing(ranges: &[(u64, u64)], length: u64) -> Ranges {
    let mut gaps = vec![];
    let mut at = 0;
    for &(start, end) in ranges {
        if start > at {
            gaps.push((at, start.min(length)));
        }
        at = at.max(end);
    }
    if at < length {
        gaps.push((at, length));
    }
    gaps.retain(|(start, end)| end > start);
    gaps
}

/// `POST /v1/objects/held`: which of these objects (`sha256:<hex>`) the machine holds for this
/// signer. Calcifer's `POST /v1/files/held` and `/v1/project-files/held` take it too.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(default)]
pub struct HeldRequest {
    pub digests: Vec<String>,
}

/// What the machine holds of each object asked, in the order asked; a stored object is held
/// whole, and asking renews it, as a `HEAD` does.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(default)]
pub struct HeldAnswer {
    pub held: Vec<HeldObject>,
}

/// `PUT /v1/objects`'s body: objects one after another, each an [`ObjectHeader`] as one JSON line and then its `length` bytes
/// (cl-1123: a tree of small files, one round trip). What the caller sends is what `POST /v1/objects/held` said the machine lacks.
pub const OBJECTS_TYPE: &str = "application/x-cozy-objects";

/// One object of a `PUT /v1/objects` body, ahead of its bytes.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ObjectHeader {
    /// `sha256:<hex>` of its bytes.
    pub digest: String,
    pub length: u64,
}

/// One object asked: the byte ranges of `digest` the machine holds.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(default)]
pub struct HeldObject {
    pub digest: String,
    /// Byte ranges `[start, end)`; none: nothing held.
    pub ranges: Ranges,
}

/// What an upload holds, as `GET /v1/objects/sha256:<hex>?length=N` streams it (`event: held`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct HeldBytes {
    /// Bytes landed, synced or not; the last event says all N.
    pub held: u64,
}

/// Whole lines of a machine log, as `GET /v1/logs/{name}` streams them (`event: lines`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LogLines {
    /// The place after them, also the event's id: a follow resumed there goes on with the next line.
    pub after: String,
    pub text: String,
}

/// When a log's line was written, unix ms: its first word, an RFC 3339 instant (the engine's own log) or Unix seconds (the TensorFS
/// and memory logs). A line that carries none goes with the line before it.
pub fn log_stamp(line: &str) -> Option<i64> {
    let word = line.split_whitespace().next()?;
    match word.parse::<jiff::Timestamp>() {
        Ok(at) => Some(at.as_millisecond()),
        Err(_) => word.parse::<f64>().ok().map(|seconds| (seconds * 1000.0) as i64),
    }
}

/// A log's `text` from its first line stamped at or after `since_ms` on (`GET /v1/logs/{name}?since_ms=`).
pub fn log_since(text: &str, since_ms: i64) -> &str {
    let mut at = 0;
    for line in text.split_inclusive('\n') {
        if log_stamp(line).is_some_and(|stamped| stamped >= since_ms) {
            return &text[at..];
        }
        at += line.len();
    }
    ""
}

/// Raw JSON, kept as its exact text: canonical bytes and 64-bit integers survive.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Json(pub Box<serde_json::value::RawValue>);

impl Json {
    /// `text` if it is JSON.
    pub fn parse(text: impl Into<String>) -> Result<Self, serde_json::Error> {
        serde_json::value::RawValue::from_string(text.into()).map(Self)
    }
    pub fn get(&self) -> &str {
        self.0.get()
    }
}

impl PartialEq for Json {
    fn eq(&self, other: &Self) -> bool {
        self.get() == other.get()
    }
}

// ---- Run ------------------------------------------------------------------------------------

/// `POST /v1/runs`: submits when `id` is new (idempotent on id per signer); the same id with
/// another spec is `run_id_conflict`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RunRequest {
    /// The caller's run id, 1-256 bytes.
    pub id: String,
    pub spec: RunSpec,
}

/// `POST /v1/runs/batch` (cl-816): work, admitted as one. Each new run is accepted with the others
/// before any prepares, so the machine packs them together, as its estimate quoted them. An update
/// is not work: it goes to `POST /v1/runs`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RunBatch {
    pub runs: Vec<RunRequest>,
    /// The id of the run of `runs` whose events the answer goes on with, asked as `text/event-stream` (cl-1172): the answer is
    /// then its [`ADMITTED`] event, and the run's events follow it as `GET /v1/runs/{id}/events` sends them from its start, so one
    /// round trip admits a run and follows it. Empty, or a machine that doesn't stream it: the answer alone, as JSON.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub follow: String,
    /// Small objects its runs read, whole (cl-1172): written here as `PUT /v1/objects/{digest}` writes them, before the runs are
    /// admitted, so a run's small inputs take no round trip of their own. Sent only to a machine whose Status advertises
    /// `node_cap::CARRIED_OBJECTS`.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub objects: Vec<CarriedObject>,
}

/// One small object a batch carries (`RunBatch::objects`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CarriedObject {
    /// `sha256:<hex>` of `data`.
    pub digest: String,
    #[serde(with = "base64_bytes")]
    pub data: Vec<u8>,
}

/// The SSE event that carries a batch's [`RunBatchAnswer`] ahead of its followed run's events (`RunBatch::follow`).
pub const ADMITTED: &str = "admitted";

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RunBatchAnswer {
    /// One per run sent, in its order.
    pub runs: Vec<Admitted>,
}

/// One run of a batch, as `POST /v1/runs` would answer it alone: its state, or its refusal.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Admitted {
    /// The machine accepted it now; false: its id and spec already named it.
    pub created: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state: Option<RunState>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub refusal: Option<crate::error::Error>,
}

/// What a run does: a call, a warm, a software update or a removal.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunKind {
    /// Every function is a call.
    #[default]
    Call,
    /// Prepare only: install and download, then succeed.
    Warm,
    /// Stage, verify and activate a software cohort at idle.
    Update,
    /// The caller's installations of the source leave the machine: an installation by
    /// its name, or a release's package (its release, or every release when empty) from the run's
    /// Hub (local/ packages from none). Their environments are deleted once no process and no
    /// other installation holds them.
    Remove,
}

/// How far a function is kept ready; each level includes the ones before it.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize,
)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum WarmLevel {
    /// Not kept: a warm set's item at this level leaves it.
    #[default]
    Off,
    /// The package environment.
    Installed,
    /// The function's bound weights in the store.
    Downloaded,
    /// A process with its imports done: no device, no VRAM.
    Imported,
    /// An executor with the model constructed, weights in the host tier.
    Host,
    /// Its weights on the GPU.
    Gpu,
    /// A warm level this reader does not know.
    #[serde(other)]
    Unknown,
}

/// What a run runs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    Release(Release),
    /// An installation this machine already holds for the signer.
    Installation(String),
    Local(LocalSource),
}

/// What a warm set's member keeps ready.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WarmSource {
    Release(Release),
    Installation(String),
}

/// One member of a caller's warm set: a function the machine keeps ready up to `level`. It is
/// the last idle thing to give its memory to a request, and comes back when room returns.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WarmItem {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<WarmSource>,
    pub entrypoint: String,
    /// None: the slots' defaults, as for a run.
    pub models: Vec<ModelChoice>,
    pub level: WarmLevel,
    /// Status only: the level it holds now (installed, downloaded, imported, host, gpu).
    pub holds: String,
    /// Status only: why that is lower than `level`.
    pub held_back: String,
    /// As [`RunSpec::lane`].
    pub lane: String,
    /// Optional typed inputs for a known GPU program. None warms weights only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub payload: Option<Json>,
}

/// The functions a caller keeps ready; [`RunSpec::set`] replaces it whole.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WarmSet {
    pub items: Vec<WarmItem>,
}

/// How urgent a run is, from the request to the scheduler (cl-1607). What a run calls has its caller's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Priority {
    /// Work nobody asked for yet, or that can wait: it gives way to any other.
    #[serde(alias = "speculative")]
    Batch,
    /// A render.
    #[default]
    #[serde(alias = "background")]
    Normal,
    /// Someone waits for the answer: it goes first, and a render on its GPU pauses at its next step. Only the machine's owner may ask
    /// for it; anyone else's run is `Normal`.
    Interactive,
}

impl Priority {
    pub fn is_normal(&self) -> bool {
        *self == Self::Normal
    }

    pub fn is_interactive(self) -> bool {
        self == Self::Interactive
    }
}

/// What a guess waits for (`RunState::waiting`) on a person's own computer while its models aren't there: they come once it's asked for.
pub const ITS_RENDER: &str = "its render";

/// What a waiting reason waits on, for a log, which says each once: a run on the GPU is one wait, whichever runs hold it meanwhile.
pub fn waits_on(why: &str) -> &str {
    let on_a_run = why.starts_with("waiting for ") && (why.ends_with(" to pause") || why.ends_with(" to finish"));
    if on_a_run { "waiting for a run" } else { why }
}

/// How much of models may be downloaded to a person's own computer, as they agreed (cl-1762). One yes counts once: whatever is sent with the
/// same `word` shares it.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Allowed {
    /// `u64::MAX`: any that their budget has room for.
    pub bytes: u64,
    /// Empty: the run has it alone.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub word: String,
}

impl Allowed {
    /// Whatever their budget has room for.
    pub fn any() -> Self {
        Self { bytes: u64::MAX, word: String::new() }
    }

    fn is_none(&self) -> bool {
        *self == Self::default()
    }
}

/// What a run runs and how: its kind, source, function, payload, inputs, models, Hub and GPUs.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RunSpec {
    pub kind: RunKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<Source>,
    pub entrypoint: String,
    /// The function's parameters, a JSON object.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub payload: Option<Json>,
    /// Objects uploaded with `PUT /v1/objects`, bound to payload fields.
    pub inputs: Vec<InputFile>,
    pub models: Vec<ModelChoice>,
    pub attention_kernel: String,
    /// On a person's own computer: what of models they agreed to download for it and what it calls. Where they have to be asked, a run that
    /// would bring more ends with `download_unagreed` (cl-1762).
    #[serde(skip_serializing_if = "Allowed::is_none")]
    pub downloads: Allowed,
    /// Dev-only: the Runtime's attention capture spec (JSON); empty: none.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub attention_capture: String,
    /// org/name: the requester's repository for the call's weights outputs, or a warm run's
    /// source model.
    pub weights_destination: String,
    /// The Hub the run reads.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hub: Option<HubAccess>,
    /// Ordinary TensorFS connection settings supplied by the caller, forwarded to Runtime.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tensorfs: Option<TensorFSOptions>,
    /// The account that org-relative references of local code name.
    pub owner: String,
    /// Provider tokens for source models, kept in memory only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub providers: Option<ProviderAccess>,
    /// The caller's whole warm set, replacing its previous one; no items clears it.
    /// The run installs and downloads every member, and its result lists each one's `level` and
    /// `held_back`. Absent: the set is left as it is.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub set: Option<WarmSet>,
    /// 0: widest group every model slot supports on this machine. Positive: at most this many
    /// GPUs, for the run and its children.
    pub gpus: u32,
    /// The main model's lane, a label (`bf16`, `fp8`, …). Empty, and every other slot: the Hub
    /// picks for the machine's hardware. For a model-only warm run with a weights destination,
    /// the lane its commit is labelled. The package's own children inherit it; another
    /// package's take none.
    pub lane: String,
    /// A real call that is the request a list item predicted (cl-1123): its key. One the machine finds identical to that item's
    /// (its run identity, `sha256` of the spec as sent, access aside) adopts what the item made ready.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub predicted: Option<String>,
    #[serde(default, skip_serializing_if = "Priority::is_normal", deserialize_with = "priority_or_normal")]
    pub priority: Priority,
    /// Project authority scope for isolating cross-request KV prefix caches across projects (`cr-445`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project_scope: Option<String>,
    /// The releases that its package's manifest lists as called, and those that they list in turn, as the caller knows them: with their
    /// digests, and their cards where it holds them. A call that names no digest takes the one here, and one that names no release the first of
    /// its package: those that some call names without a release stand first.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub calls: Vec<Release>,
}

/// The caller's provider tokens, for models a run makes from a provider source.
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProviderAccess {
    pub huggingface: String,
    pub civitai: String,
}

/// The tokens are never printed.
impl std::fmt::Debug for ProviderAccess {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProviderAccess").finish_non_exhaustive()
    }
}

/// A published release by name (th-245): a machine that holds no installation of it reads its
/// card and locked requirements at the Hub by name.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Release {
    /// org/name
    pub package: String,
    /// Empty: the newest its signer holds here, else the Hub's newest.
    pub release: String,
    /// The release digest its files must have (`hub::types::release_digest`): a project's lock, or the card this computer
    /// keeps (xs-196). Empty: none.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub digest: String,
    /// The release's install card from its controller, which holds it (cl-1127): `sha256:<hex>` of a `hub::release::Release` as JSON, written
    /// with `PUT /v1/objects`, its `module.wasm` too. The machine checks it, installs from it and reads nothing of the release at its Hub.
    /// Empty: it reads the Hub's install plan.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub card: String,
}

impl Release {
    /// `package` at `release`, whose files have `digest`. A built-in is only its package, as Cozy writes it: a machine runs its own
    /// Cozy's, whatever version it is on (cl-1615).
    pub fn of(package: &str, release: &str, digest: &str) -> Self {
        match crate::builtins::find(package) {
            Some(own) => Self { package: own.package.to_owned(), ..Default::default() },
            None => Self { package: package.to_owned(), release: release.to_owned(), digest: digest.to_owned(), card: String::new() },
        }
    }

    /// `org/name[@release]`.
    pub fn name(&self) -> String {
        self.at(&self.package)
    }

    /// `org/name/function[@release]`, as a run of it is named.
    pub fn function(&self, function: &str) -> String {
        self.at(&format!("{}/{function}", self.package))
    }

    fn at(&self, path: &str) -> String {
        match self.release.as_str() {
            "" => path.to_owned(),
            release => format!("{path}@{release}"),
        }
    }
}

/// Local code: `manifest` names a JSON object written with `PUT /v1/objects`:
/// `{package: "local/<dist>", release, python_requires, python_version, callees: {distribution:
/// package}}` and its code, by content. The project is installed editable from `files: [{name,
/// digest, length, executable}]`: the project and the path dependencies its lock names, each file
/// under their common directory, with `project` the project's directory there. The machine keeps a
/// tree per manifest and an environment per signer, package and what it is built from (lock,
/// pyproject, path dependencies, wheels): an edit to the code alone reuses it. `wheels: [{name,
/// digest, length}]` are locked dependencies the caller carries because the machine cannot fetch
/// them. Members are objects the same signer wrote. No machine reads a host path: a manifest naming
/// `path` is refused, `local_source_path_refused`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LocalSource {
    /// `sha256:<hex>` of the manifest object.
    pub manifest: String,
}

/// An uploaded object bound to a payload field.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct InputFile {
    /// The payload field path, list index included.
    pub field: String,
    /// `sha256:<hex>`
    pub digest: String,
    pub length: u64,
    pub media_type: String,
    pub order: u32,
}

/// The parameter of a model-only upload's base (`cozy model upload --base`): `base` keeps the
/// base's components the uploaded model lacks and takes its own in place of the base's;
/// `base:<component>[,…]` replaces only those: the uploaded model's of each name, or its one
/// component with tensors under every name. Of Hub checkpoints the machine holds only headers and
/// trees: their components stay the Hub's.
pub const BASE: &str = "base";
/// A weights upload's choice `add:<component>/<path>`: a file it adds to the checkpoint as that component's asset.
pub const ADD: &str = "add:";

/// One model slot's choice, by name (th-245: the machine resolves it at the Hub). A Hub model is
/// `repository` at `release` (empty: the newest) in `lane`, else in the lane the Hub picks for
/// the machine's hardware. `manifest` names a commit (or a header) by hash: one of the
/// repository's at the Hub (with `repository`), or one this machine holds (without). A slot with
/// no choice takes its declared default release, a callee's included (`<package>/<path>`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelChoice {
    /// A root slot parameter or full slot path; in a model-only upload, [`BASE`] names the model
    /// it starts from.
    pub parameter: String,
    // The supported machine protocol still names this field repository.
    #[serde(rename = "repository")]
    pub model: String,
    pub release: String,
    pub lane: String,
    /// `sha256:<hex>`
    pub manifest: String,
    pub manifest_length: u64,
    /// Each by name, a hash of the owner's, or a provider source.
    pub adapters: Vec<Adapter>,
    /// A provider source (`hf://<org>/<repo>@<rev>[/member]`, `civitai://<version>[/file]`) the
    /// machine makes the slot's model from, under these reviewed `profiles` (none: the one its
    /// headers select); never with repository or manifest. A model-only warm upload also accepts
    /// `input://<field>` naming its retained tree input: a plain CozyTensors folder, without
    /// selectors or conversion profiles. Missing folder payload must already be at the endpoint. A
    /// file reaches a machine only as `object://`: a path on it is refused, `local_model_path_refused`.
    pub source: String,
    pub profiles: Vec<String>,
    /// The base component a LoRA source was trained on, as its uploader says (`--trained-on`);
    /// empty: what its producer's fields declare, or nothing.
    pub trained_on: String,
    /// What a source's components are, by name (`*`: the only one with weights), as its uploader says (`--arch`), in place
    /// of what they're detected as.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub archs: std::collections::BTreeMap<String, String>,
    /// Optional explicit checkpoint component selection (from `REF:component,…`, e.g.
    /// `prunaai/p-h3-image@0.2.1:prompt_upsampler` overriding a generic `model` slot).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub components: Vec<String>,
    /// Where the slot's model is itself a LoRA: how strongly it's applied, as [`Adapter::strength`]. None for any other model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strength: Option<String>,
}

/// An adapter (a LoRA) on one component of a slot's model, at `strength`: a Hub model or a provider source.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Adapter {
    pub component: String,
    pub model: String,
    pub release: String,
    pub lane: String,
    /// `sha256:<hex>`, a commit of `model` by hash; else `model` at `release`, `lane`.
    pub manifest: String,
    /// Canonical decimal; empty means 1. Calcifer gives a LoRA it was given without a strength its
    /// recommended one first.
    pub strength: String,
    /// The weight's retired spelling (xs-282), only in a run asked before the rename: the machine refuses it, never running it
    /// at another weight.
    #[serde(rename = "scale", skip_serializing_if = "Option::is_none")]
    pub retired_scale: Option<String>,
    /// A provider source (`civitai://<version>`, `hf://…`) made here and normalized at ingest,
    /// under these reviewed `profiles` (none: the one its headers select); never with `model`.
    pub source: String,
    pub profiles: Vec<String>,
}

/// A Hub a run reads. Public content is read anonymously.
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HubAccess {
    pub origin: String,
    /// An origin's private CA (DER, base64), when it has one.
    #[serde(with = "base64_bytes", skip_serializing_if = "Vec::is_empty")]
    pub ca_der: Vec<u8>,
    /// The run capability its computer signed for this machine's workload key (cl-675): what
    /// the signer's runs here read and write at this Hub, redeemed by the machine alone (AuthKit's
    /// jwt-bearer grant). Empty for runs that read only public releases.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub capability: String,
    /// What its sender calls this Hub, whatever address it's read at: what's kept of its models goes by that. Only to this computer's own
    /// machine; empty: its origin.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub name: String,
    /// It carries no capability, and its sender sends one if a model isn't on the machine: the run waits for it, `needs_access`.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub signs: bool,
}

impl std::fmt::Debug for HubAccess {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HubAccess")
            .field("origin", &self.origin)
            .field("capability", &(!self.capability.is_empty()).then_some("<redacted>"))
            .finish_non_exhaustive()
    }
}

/// One entry of a run's log, as `GET /v1/runs/{id}/events` sends it: SSE `event: <variant>`,
/// `id: <sequence>` for durable entries.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RunEvent {
    /// 0: a frame that is not in the log (the snapshot, progress before acceptance, live state).
    #[serde(default)]
    pub sequence: u64,
    #[serde(default)]
    pub at_ms: i64,
    pub event: Event,
}

/// What a run's log entry carries; its variant is the SSE event name.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Event {
    State(RunState),
    Progress(Progress),
    Product(Product),
    Log(LogLine),
    Outcome(Outcome),
    Call(Call),
    Gpu(GpuAllocation),
    /// Live, never in its log: its SSE data is the Responses API's event object alone.
    #[serde(rename = "response.output_text.delta")]
    OutputTextDelta(OutputTextDelta),
    /// What the model thinks before it answers: live as the words are, and never part of them.
    #[serde(rename = "response.reasoning_text.delta")]
    ReasoningTextDelta(OutputTextDelta),
    /// What calls the model is writing: live as the words are, and never part of them.
    #[serde(rename = "response.calling.delta")]
    CallingDelta(OutputTextDelta),
}

impl Event {
    /// Its SSE event name.
    pub fn name(&self) -> &'static str {
        match self {
            Event::State(_) => "state",
            Event::Progress(_) => "progress",
            Event::Product(_) => "product",
            Event::Log(_) => "log",
            Event::Outcome(_) => "outcome",
            Event::Call(_) => "call",
            Event::Gpu(_) => "gpu",
            Event::OutputTextDelta(_) => OUTPUT_TEXT_DELTA,
            Event::ReasoningTextDelta(_) => REASONING_TEXT_DELTA,
            Event::CallingDelta(_) => CALLING_DELTA,
        }
    }
    /// The SSE event names a run's stream carries.
    pub const NAMES: [&'static str; 10] = [
        "state", "progress", "product", "log", "outcome", "call", "gpu", OUTPUT_TEXT_DELTA, REASONING_TEXT_DELTA, CALLING_DELTA,
    ];
}

/// The Responses API's event for words a text output made (xs-209).
pub const OUTPUT_TEXT_DELTA: &str = "response.output_text.delta";
/// The Responses API's event for what a model thinks before it answers.
pub const REASONING_TEXT_DELTA: &str = "response.reasoning_text.delta";
/// Calls that a model is writing, a [`Calling`] a line.
pub const CALLING_DELTA: &str = "response.calling.delta";

/// Words a run's text output made since its follower last heard (xs-209), as the Responses API's
/// `response.output_text.delta` says them: live, held only in memory while the run goes, and each
/// follower's from its own place (one attaching mid-run hears the words so far first). `item_id`
/// is the output's name, `<name>/<n>` for a list's item `n`; `output_index` that item's place, from 0.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OutputTextDelta {
    #[serde(rename = "type")]
    pub kind: String,
    pub item_id: String,
    pub output_index: u32,
    pub content_index: u32,
    pub delta: String,
    /// Its place on its follower's stream, from 0.
    pub sequence_number: u64,
    /// Starting UTF-8 byte offset of `delta` within the item's committed output text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub byte_offset: Option<u64>,
    /// It says no more: these are its last words, maybe none. What's left is to keep them.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub ended: bool,
}

impl OutputTextDelta {
    /// `delta` of output `output`'s item `index` (0: a single output; from 1, a list's).
    pub fn new(output: &str, index: u32, delta: String, sequence_number: u64) -> Self {
        let item_id = if index == 0 { output.to_owned() } else { format!("{output}/{index}") };
        Self { kind: OUTPUT_TEXT_DELTA.into(), item_id, output_index: index.saturating_sub(1), content_index: 0, delta, sequence_number, byte_offset: None, ended: false }
    }

    /// The same words as thinking: its item, offsets and place are the thinking's own.
    pub fn reasoning(mut self) -> Self {
        self.kind = REASONING_TEXT_DELTA.into();
        self
    }

    /// The same for the calls it writes.
    pub fn calling(mut self) -> Self {
        self.kind = CALLING_DELTA.into();
        self
    }

    /// Attach the exact committed starting UTF-8 byte offset for gap-free lag recovery.
    pub fn with_byte_offset(mut self, byte_offset: u64) -> Self {
        self.byte_offset = Some(byte_offset);
        self
    }

    /// The output and item it is of: `(name, 0)` for a single output, `(name, n)` for a list's item `n`.
    pub fn output(&self) -> (&str, u32) {
        match self.item_id.split_once('/') {
            Some((name, n)) => (name, n.parse().unwrap_or(0)),
            None => (self.item_id.as_str(), 0),
        }
    }
}

/// What is known of a call while the model writes it. The whole call is in its result.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Calling {
    /// Its place among the answer's calls, from 0.
    pub index: u32,
    /// Its function.
    pub name: String,
    /// Its first argument, as a call's arguments are said; `{}` until that's written.
    pub arguments: String,
}

/// A root run's GPU allocation changed: `grant` binds its lane, `wait` queues it behind `behind`
/// (a run id), `release` ends its lane (`Context.release_gpus()` or its exit).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GpuAllocation {
    pub state: String,
    /// The lane, as machine GPU indices.
    pub gpus: Vec<u32>,
    pub width: u32,
    pub behind: String,
    /// `wait`: about how long until it gets them, ms, as the machine's packing times the runs holding them (cl-1187); 0: not known,
    /// as none of them has been timed there.
    #[serde(skip_serializing_if = "is_zero")]
    pub left_ms: u64,
}

/// A run as its machine tracks it: number, state, log head, what it waits for and its times.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RunState {
    pub id: String,
    /// This machine's run number.
    pub number: u64,
    /// queued, preparing, needs_access (a restart interrupted its preparation: the same id and spec
    /// sent again bring its access), starting (out of its queue, its executor starting: `waiting` says
    /// what it does, `importing <package>`, `starting the executor`), running, succeeded, failed, canceled
    pub state: String,
    /// The log's head.
    pub sequence: u64,
    pub attempt: u32,
    /// Why a queued run waits, for people. A run another of this machine's clients sent is named by its id there
    /// (`run-<hex>`), which its client names as people know it.
    pub waiting: String,
    /// Its place in this machine's line while it waits there, 1 next.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub place: Option<u32>,
    /// The runs it waits for, by id (an update waits for those in flight).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub waiting_for: Vec<String>,
    /// When it last left this machine's line, Unix ms: from then on its files are taken from its project's folder. 0 until it first does.
    pub starting_at_ms: u64,
    /// When it began executing (`running`), Unix ms: its time counts from here, never its queue's.
    /// 0 before it does.
    pub started_at_ms: u64,
    /// What it runs, `<package>/<function>`; empty for an update.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub target: String,
    /// When the machine accepted it and when it ended, Unix ms; 0 until then.
    pub accepted_at_ms: u64,
    pub finished_at_ms: u64,
    /// A list item's (`StatusFrame::ahead`): how ready its machine is for it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub readiness: Option<Readiness>,
    /// Why a list's item failed (`StatusFrame::ahead`, cl-1104): what its caller decides by whether to send it again. Or why a run that
    /// ended comes without its outcome (cl-806).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<Reason>,
    /// Evidence-based liveness verdict from this machine's meters (`design/liveness.md` §2, xs-254).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub liveness: Option<platform::liveness::Report>,
    /// Machine GPU indices this run currently holds (empty while queued or on CPU).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gpus: Vec<u32>,
}

/// How ready a machine is for a predicted request (cl-1123): `planning` (its request not planned yet), `installing`, `downloading`,
/// `ready` (its weights here), `loading`
/// (its executor starting and its weights going onto a GPU), `loaded` (they are there: its first step loads nothing), `evicted`
/// (a run took that GPU memory since). `done`/`total` count what the stage counts, in bytes; `reason` says why
/// it stops where it is (`refused`: the machine won't make it ready, and why).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(default)]
pub struct Readiness {
    pub stage: String,
    pub done: u64,
    pub total: u64,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub reason: String,
    /// Machine GPU indices this preload is loading onto or resident on (empty before GPU placement).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gpus: Vec<u32>,
}

/// `GET /v1/runs`: the runs the caller reads, newest first; on a rental its owner reads every
/// one, whichever of its clients sent it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RunList {
    pub runs: Vec<RunState>,
}

/// How far a run's current stage is: counts, bytes and step times.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Progress {
    pub stage: String,
    /// How far the run is: its time running over its machine's estimate of its whole, short of 1;
    /// -1: no estimate.
    pub fraction: f64,
    pub completed: u64,
    pub total: u64,
    /// What `completed` counts (`calcifer::Progress::unit`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub unit: String,
    pub bytes_done: u64,
    pub bytes_total: u64,
    /// The latest step's time, while a stage steps.
    pub step_ms: f64,
    /// The median of its last five steps after the first, which carries the stage's setup: its
    /// steady pace, robust to a slow step; 0 before its second.
    pub step_steady_ms: f64,
    /// How far this stage is, when it says.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stage_fraction: Option<f64>,
    /// The number of the run's newest preview (`path::PREVIEW`), from 1; 0: none.
    #[serde(skip_serializing_if = "no_preview")]
    pub preview: u64,
    /// The downloads it waits on (cl-1205) and the installs another job builds (cl-1218), by their `Operation::id` in
    /// `StatusFrame::activity`, installs first: while it does, `stage` says so and its bytes are theirs, never its own.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub waiting_on: Vec<String>,
}

fn no_preview(n: &u64) -> bool {
    *n == 0
}

/// A weights output's commit: `revision` (`sha256:<tree>`) of `repo_id`, in `lane`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(default)]
pub struct CheckpointRef {
    #[serde(rename = "repo_id")]
    pub model_id: String,
    pub revision: String,
    pub lane: String,
}

/// One revision of an output: a single output is replaced by each, a list output grows. Byte
/// outputs use `GET /v1/runs/{id}/outputs/{output}`; checkpoints are immutable references.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Product {
    pub output: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoint: Option<CheckpointRef>,
    /// A list item's 1-based index; 0 for a single output.
    pub index: u32,
    pub rev: u64,
    pub length: u64,
    /// `sha256:<hex>` of these bytes.
    pub digest: String,
    pub media_type: String,
    pub label: String,
    /// Media time, for a growing video.
    pub duration_us: u64,
    /// These bytes extend the previous revision's, from here.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub appended_from: Option<u64>,
}

/// A line the run logged, at its level.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LogLine {
    pub level: String,
    pub text: String,
    /// A warning the machine says of the run itself, by its stable code (`gpu_throttled`, `runtime_without_kernels`): its
    /// controller keeps it among the run's warnings (cl-913). Empty: a line only.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub code: String,
}

/// How a run ended: status, reason, result and outputs, with its measurements and memo facts.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Outcome {
    /// succeeded, failed, canceled
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<Reason>,
    /// The result, canonical JSON, assets as digests.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Json>,
    pub outputs: Vec<Product>,
    /// What its executor measured, canonical JSON: `attribution` (stage and step tracks),
    /// `execution` (degree, ranks with the GPU and attention each served, executor boot,
    /// construction load and warm) and `observations` (attention rows). None for a run that ran
    /// on no device.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub measurements: Option<Json>,
    /// Its own time running its callable, every attempt summed; 0: unknown.
    pub execution_ms: u64,
    /// Of that, the time in which it only waited for its calls: for a GPU, their weights or their executors, while none of them
    /// computed. The next run needn't wait so (cl-1822).
    #[serde(skip_serializing_if = "is_zero")]
    pub waited_ms: u64,
    /// A memoizable callable's computation (`sha256:<hex>`), whether it ran or was answered.
    pub computation_digest: String,
    /// Answered from a result this machine held: nothing ran.
    pub memoized: bool,
    /// Why it was neither looked up nor held (its author's condition unmet, e.g. "seed not given").
    pub unmemoized: String,
    /// What keyed a memoizable callable's code: `closure` (its module and the modules of its
    /// package it imports), `package` (its package's whole source) or `identity` (another
    /// package's declared operation identity). Empty from a machine that predates it.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub memo_basis: String,
    /// How its executor served the request other than as sent, in the executor's order. Advisory.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub adjustments: Vec<Adjustment>,
    /// The GPU it ran on, by name (`NVIDIA GeForce RTX 4090`), as its controller recorded it: what
    /// a later run's time left is learned from on another machine of that GPU. Empty: unknown.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub gpu: String,
    /// Number of GPUs allocated to execute this run (`1` for single-GPU, `>= 2` for multi-GPU gang); none when CPU-only or unknown.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_width: Option<u32>,
    /// The priority it was scheduled at, whatever it asked for. None: nobody said it, or by a word this cozy doesn't know. An engine says
    /// `normal` for a run it has stored with such a word.
    #[serde(skip_serializing_if = "Option::is_none", deserialize_with = "known_priority")]
    pub priority: Option<Priority>,
}

/// A run's record is read whole though a newer cozy stored a priority this one has no word for.
fn known_priority<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<Priority>, D::Error> {
    Ok(serde_json::from_value(serde_json::Value::deserialize(d)?).unwrap_or_default())
}

/// A run isn't refused, and what's stored not unreadable, for a priority only a newer cozy knows.
pub fn priority_or_normal<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Priority, D::Error> {
    Ok(known_priority(d)?.unwrap_or_default())
}

/// One request field served other than as sent.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(default)]
pub struct Adjustment {
    /// Its path in the request: `steps`, `assets.2.asset`.
    pub field: String,
    /// `adjusted`, `clamp`, `warn` or `ignored` (an input the function has no use for).
    pub kind: String,
    pub requested: String,
    pub applied: String,
    pub reason: String,
    /// `handler`, or what the Runtime applied: `policy`, `checkpoint:…`, `adapter:…`.
    pub source: String,
}

/// Why a run or call did not succeed: a stable code, message and origin, with detail and next commands.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(default)]
pub struct Reason {
    pub code: String,
    pub message: String,
    /// request, runtime, author, machine
    pub origin: String,
    /// A failed call's traceback, else its executor's stderr: the last lines, secrets masked.
    /// It explains the failure after its machine is gone.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub detail: String,
    /// The exact commands to run next, when a refusal leaves one; at most two.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub next: Vec<String>,
    /// With `machine_disk_full`, of a run that began nothing, and with `download_unagreed`: the bytes its models still take there (cl-1762).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub needs_bytes: u64,
}

/// What a machine without room for a job's models said they take there (`Reason::needs_bytes`), where its quote had counted less.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DiskNeeds {
    /// The machine that said it, and all that its models took then (`NodeStatus`): once it holds more, some of these may be there.
    pub worker_id: String,
    pub models_bytes: u64,
    pub bytes: u64,
}

/// One settled call the run made: a child run, or an effect such as its weights publication.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Call {
    /// The child run's id.
    pub run: String,
    /// Its index among the run's calls.
    pub index: u32,
    pub function: String,
    /// The author's label for it.
    pub label: String,
    /// succeeded, failed, canceled
    pub status: String,
    pub called_at_ms: i64,
    pub finished_at_ms: i64,
    /// Its executor's, as [`Outcome::measurements`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub measurements: Option<Json>,
    /// Why it did not succeed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<Reason>,
    /// Answered from a result this machine held; nothing ran.
    pub memoized: bool,
    /// A memoized call's computation (`sha256:<hex>`), ran or answered.
    pub computation_digest: String,
    /// Why a memoizable call was neither looked up nor held ("seed not given").
    pub unmemoized: String,
    /// As [`Outcome::memo_basis`].
    #[serde(skip_serializing_if = "String::is_empty")]
    pub memo_basis: String,
}

// ---- Predicted requests ---------------------------------------------------------------------

/// `PUT /v1/upcoming` (cl-967, Paul 11-12): the jobs the caller will send here, nearest first, its whole list, replacing its last.
/// Each is made ready behind every run, in its order; one the list drops stops. A run later sent for it finds what it made ready.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Upcoming {
    pub jobs: Vec<Predicted>,
}

/// `PUT /v1/prepare` (cl-967): what the caller expects demand for here with no job yet, its whole list, replacing its last: its
/// guesses (cl-1104: what a render of a box would run, from the moment a tool is on it), and many shots of one function queued
/// elsewhere with this machine new. Each behind every upcoming job and every run's guesses, and no job: it holds no rental, gives
/// the install line and the disk to any run, and what only it brought is the first to go. One the list drops stops once what the
/// list replaced it with is in the download line, so what both read never stops; what landed stays. The likeliest asked next comes
/// first (cl-1278): the machine downloads what each item needs in the list's order, and a new list moves the items it holds.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Prepare {
    pub items: Vec<Predicted>,
}

/// A request the caller predicts it may send here (cl-1123; Paul, 11-17: "calcifer only has to worry about what it knows, i.e., it
/// predicts what the user MAY want in the future, and the remote machine only needs to worry about what it's told, what a request MAY
/// look like, to ensure it's ready for it"): the exact spec a run of it would carry, its payload bound and its seed fixed. The machine
/// plans it as it plans that run (its function's needs rules on its payload, its lane for this machine's GPUs, its store) and makes
/// it ready: its code installed, what it needs downloaded. Nothing of components, lanes or downloads is said. Its readiness shows in
/// Status (`ahead`), its downloads in `StatusFrame::activity` with its id among their `runs`: `cozy:upcoming:<key>`, or
/// `cozy:prepare:<key>`. A run later sent naming the key (`RunSpec::predicted`) with the same spec adopts it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Predicted {
    /// The caller's name for it: an upcoming job's key, the one its run is sent under.
    pub key: String,
    pub spec: RunSpec,
    /// Local code's interface as its caller read it statically, none for a release (cl-1123): the machine resolves its slots and
    /// fetches its needs while it installs the code, which its own reading waits on. Never the request: not in its identity.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub interface: Option<Json>,
    /// The machine keeps it only while its caller lists it and follows the machine's Status: its caller sends its lists again once it
    /// follows it again.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub connected: bool,
}

// ---- Estimate -------------------------------------------------------------------------------

/// A job the estimator quotes a machine for (`api::estimate::quote`, cl-967): Calcifer's, from what the machine pushes.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EstimateJob {
    /// The caller's name for it, answered back.
    pub key: String,
    /// `org/package/function@release` (no release: any held here), or `sha256:<hex>/function`:
    /// local code by its manifest's digest.
    pub function: String,
    /// The checkpoints it reads.
    pub models: Vec<ModelRef>,
    pub size: JobSize,
    /// The user's GPU count; 0: the machine chooses.
    pub gpus: u32,
    /// It builds a model on a GPU, itself or a call it makes: a machine with none takes it only on a time that stands on something.
    pub gpu: bool,
    /// The caller's runs of it at one GPU on this machine, else on others of its kind, newest first: what it is timed by where this
    /// machine has measured none of the function, scaled to its size as the machine's own are (`estimate::Shape`).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub prior: Vec<TimedRun>,
    /// How many of this machine's own runs `prior` is, which its frame doesn't time (a project's private runs, cl-1047): its quote
    /// is then Measured. 0: runs elsewhere.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub prior_runs: u32,
    /// The soonest it can start, ms from now: when what it reads is made.
    #[serde(skip_serializing_if = "is_zero")]
    pub after_ms: u64,
    /// What it reads is made at a time unknown, after work nothing times: so is its start.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub after_untimed: bool,
    /// Its time on one GPU of this machine by its function's own formula over its benchmark rows (`needs::Cost::on`, cl-1286), and
    /// what that stands on: what it is timed by where the machine has no runs of it. None: it declares none, or none gives a time here.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub formula_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub formula_basis: Option<Basis>,
    /// That formula's time here at each size its runs ran at, here and on the caller's other machines (`prior` too): how they scale to
    /// its size (`estimate::Shape`).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub formula_at: Vec<(JobSize, f64)>,
    /// About what its files take where a machine keeps them in memory (`StatusFrame::files_memory_bytes`). 0: its project isn't encrypted.
    #[serde(skip_serializing_if = "is_zero")]
    pub files_bytes: u64,
    /// What a machine that refused it for its disk said it takes there.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub disk: Option<DiskNeeds>,
    #[serde(default, skip_serializing_if = "Priority::is_normal", deserialize_with = "priority_or_normal")]
    pub priority: Priority,
}

fn is_zero(n: &u64) -> bool {
    *n == 0
}

fn is_zero_u32(n: &u32) -> bool {
    *n == 0
}

/// A checkpoint a job reads, as the catalog resolved it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelRef {
    /// `sha256:<hex>`: a checkpoint tree or header.
    #[serde(rename = "commit")]
    pub checkpoint: String,
    /// Its weights' bytes as the catalog lists them: what a machine that holds none of it fetches.
    pub bytes: u64,
    /// Its repository (`org/name`): a queued run fetching it (`Queued::models`) brings it for this job too.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub model: String,
    /// What a run of the job's function read of it on another machine (`Read::bytes`): what one that holds none of it fetches. Zero:
    /// unknown.
    #[serde(skip_serializing_if = "is_zero")]
    pub reads: u64,
    /// The components its slot reads (cl-1104): of what a machine's runs of the function read of the checkpoint, those this job
    /// fetches. None: all it reads of it.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub components: Vec<String>,
    /// The lane it runs at, as the Hub's placement or its slot names it; empty: the machine's pick, unknown here. Its function's
    /// benchmark rows are read at this lane (cl-1279).
    #[serde(skip_serializing_if = "String::is_empty")]
    pub lane: String,
    /// It was chosen over its slot's default (a box's model, `--model`): rows naming no model, the default's, don't time it.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub picked: bool,
    /// Those of `components` that it doesn't have, as its header says: what's asked of it can't be made with it.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub lacks: Vec<String>,
}

/// What a job makes, by the variables a function's time scales with: its function's own (`estimate.size`, cl-1286: `needs::Cost`),
/// else those `of` guesses from its input (each above 0). A declared one may be 0, a switch off, which no ratio scales by; each unknown
/// one is absent.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct JobSize {
    #[serde(flatten)]
    pub values: std::collections::BTreeMap<String, f64>,
    /// The pictures and videos it reads, where its caller counted them (a box's mentions and slots): no unit of its time, but which
    /// measured request it is most like (`estimate::References`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub refs: Option<u32>,
    /// Its variables are its function's own (`needs::Cost`), and nothing but them says its time: the function has no formula, which
    /// would say itself what it reads of a run. Never sent.
    #[serde(skip)]
    pub declared: bool,
}

impl PartialEq for JobSize {
    fn eq(&self, other: &Self) -> bool {
        self.values == other.values && self.refs == other.refs
    }
}

/// On the wire a whole value is written whole, and `frames`, `steps` and `tokens` always are (rounded): a cozy before named variables
/// reads those three as integers in a Status frame, and the Hub refuses a row whose request has them otherwise.
impl Serialize for JobSize {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(None)?;
        for (name, n) in &self.values {
            let whole = matches!(name.as_str(), "frames" | "steps" | "tokens") || n.fract() == 0.0;
            match whole && n.abs() < 9.0e15 {
                true => map.serialize_entry(name, &(n.round() as i64))?,
                false => map.serialize_entry(name, n)?,
            }
        }
        if let Some(refs) = self.refs {
            map.serialize_entry("refs", &refs)?;
        }
        map.end()
    }
}

impl JobSize {
    /// Its variable `name`.
    pub fn get(&self, name: &str) -> Option<f64> {
        self.values.get(name).copied()
    }

    /// Whether a run of size `ran` times this one. One from before the function declared a variable lacks it, and how far apart the two
    /// are in it can't be told, so it doesn't.
    pub fn timed_by(&self, ran: &JobSize) -> bool {
        !self.declared || self.values.keys().all(|name| ran.values.contains_key(name))
    }

    /// The guess, for a function that declares no size: `megapixels`, else `width` by `height` or
    /// `resolution` preset (`1080p`, `768p`, `720p`, `540p`, `4k`, `WxH`); `frames`, `steps`,
    /// `tokens`, and `seconds` (`duration_s`, `seconds`, summed `duration`, or `end_s - start_s`).
    /// For callers and the machine's history alike.
    pub fn of(input: &serde_json::Value) -> Self {
        fn durations(value: &serde_json::Value) -> f64 {
            match value {
                serde_json::Value::Object(map) => map
                    .iter()
                    .map(|(key, value)| match (key.as_str(), value.as_f64()) {
                        ("duration", Some(seconds)) => seconds.max(0.0),
                        _ => durations(value),
                    })
                    .sum(),
                serde_json::Value::Array(items) => items.iter().map(durations).sum(),
                _ => 0.0,
            }
        }
        fn resolution_megapixels(raw: &str) -> Option<f64> {
            let trimmed = raw.trim().to_ascii_lowercase();
            if trimmed.is_empty() {
                return None;
            }
            if let Some((w, h)) = trimmed
                .split_once('x')
                .or_else(|| trimmed.split_once('×'))
            {
                let w: f64 = w.trim().parse().ok()?;
                let h: f64 = h.trim().parse().ok()?;
                if w > 0.0 && h > 0.0 {
                    return Some((w * h) / 1e6);
                }
                return None;
            }
            match trimmed.as_str() {
                "4k" | "2160p" | "uhd" => Some((3840.0 * 2160.0) / 1e6),
                "1440p" | "qhd" => Some((2560.0 * 1440.0) / 1e6),
                "1080p" | "fhd" | "hd" => Some((1920.0 * 1080.0) / 1e6),
                "768p" => Some((1280.0 * 768.0) / 1e6),
                "720p" => Some((1280.0 * 720.0) / 1e6),
                "540p" => Some((960.0 * 540.0) / 1e6),
                "480p" => Some((854.0 * 480.0) / 1e6),
                other => {
                    let h: f64 = other.strip_suffix('p')?.trim().parse().ok()?;
                    (h > 0.0).then_some(((h * 16.0 / 9.0) * h) / 1e6)
                }
            }
        }
        let number = |key: &str| input.get(key).and_then(serde_json::Value::as_f64).filter(|n| *n > 0.0);
        let count = |key: &str| input.get(key).and_then(serde_json::Value::as_u64).filter(|n| *n > 0);
        let span_s = number("end_s").and_then(|end| {
            let start = input
                .get("start_s")
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(0.0)
                .max(0.0);
            (end > start).then_some(end - start)
        });
        let seconds = number("duration_s")
            .or_else(|| number("seconds"))
            .or_else(|| {
                let d = durations(input);
                (d > 0.0).then_some(d)
            })
            .or(span_s);
        let megapixels = number("megapixels")
            .or_else(|| Some(number("width")? * number("height")? / 1e6))
            .or_else(|| {
                input
                    .get("resolution")
                    .and_then(serde_json::Value::as_str)
                    .and_then(resolution_megapixels)
            });
        let guessed = [
            ("megapixels", megapixels),
            ("frames", count("frames").map(|n| n as f64)),
            ("steps", count("steps").map(|n| n as f64)),
            ("tokens", count("tokens").map(|n| n as f64)),
            ("seconds", seconds),
        ];
        JobSize { values: guessed.into_iter().filter_map(|(name, value)| Some((name.to_owned(), value?))).collect(), ..Default::default() }
    }

    /// How much longer `self` takes than `other`: the product of each variable both know above 0 (a switch off scales nothing).
    pub fn ratio(&self, other: &JobSize) -> f64 {
        (self.values.iter()).filter_map(|(name, a)| Some((*a, other.get(name)?))).filter(|(a, b)| *a > 0.0 && *b > 0.0).map(|(a, b)| a / b).product()
    }
}

/// When one job would run here. Times are milliseconds from the answer, so machines' clocks never
/// enter a comparison of them.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Quote {
    pub key: String,
    /// It can run here at all; one that can't has no times.
    pub fits: bool,
    /// Why it can't: `gpu_lost`, `no_gpu` (none, and nothing measured says it runs without one), `gpu_unusable` (one that Cozy can't use), `machine_memory_small` (its files, which
    /// an encrypted project keeps only in memory there: `StatusFrame::files_memory_bytes`), `machine_disk_full` (its weights,
    /// the disk).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub refusal: Option<Reason>,
    /// With `machine_disk_full`, the bytes its disk lacks for them, after all the store could free (cl-1175).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub short_bytes: u64,
    /// The GPUs it would run on; 0: none.
    pub width: u32,
    /// When it would start and finish, ms from now. None: it can't run here, or unknown: its time, or that of a run it waits for,
    /// stands on nothing measured.
    pub start_ms: Option<u64>,
    pub finish_ms: Option<u64>,
    /// Its code's install and, its weights not here, their download and load onto the GPUs: part of `start_ms`.
    pub prepare_ms: u64,
    /// How many runs and jobs start here before it.
    pub queue_position: u32,
    pub basis: Basis,
    /// Its time is the function's warm one there: the model held, its plan compiled.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub warm: bool,
    /// Its weights' bytes it downloads there first (cl-967).
    #[serde(skip_serializing_if = "is_zero")]
    pub fetch_bytes: u64,
}

/// What a quote's run time stands on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum Basis {
    /// Runs of the function on this machine.
    Measured,
    /// Runs of it elsewhere on this card: the caller's `prior_ms`, else another of the caller's machines' (cl-1107).
    Prior,
    /// Its release's benchmark of this card (`estimate::References`, cl-1024), scaled to its size.
    Reference,
    /// Estimated: another of the caller's machines' runs of it on another card (cl-1107), else its release's benchmark of another
    /// card, scaled to this one by how the two compare across the functions both were measured on (`References::time`; Paul 11-15,
    /// "a rough guess"). Never counted as measured.
    Scaled,
    /// Nothing measured relates to it: its time is unknown.
    #[default]
    None,
    /// A basis this reader does not know.
    #[serde(other)]
    Unknown,
}

// ---- Status ---------------------------------------------------------------------------------

/// Probed GPU-to-GPU interconnect topology reported once at machine startup via NVML.
/// Drives automatic multi-GPU Ulysses width selection and interconnect-calibrated latency scaling.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum InterconnectClass {
    /// All-to-all NVSwitch / full-mesh NVLink (H100/H200/B200 SXM, ~300–900 GB/s/GPU).
    NvSwitchFull,
    /// Pairwise NVLink islands (e.g. 2-GPU NVLink bridges on 4x/8x PCIe boards).
    NvLinkIslands { island_size: u32 },
    /// PCIe Gen4/Gen5 with P2P or fast host-pinned copy (~25–64 GB/s/GPU).
    PcieFast,
    /// PCIe Gen3 / cross-NUMA / no-P2P host bounce (~10–16 GB/s/GPU).
    PcieSlow,
}

/// Where a machine's memory can go beside RAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Swap {
    /// Nowhere: its container may not swap, or its host has no swap.
    Off,
    /// Compressed, in RAM.
    Zram,
    /// To a disk.
    Disk,
    #[serde(other)]
    Unknown,
}

impl Swap {
    /// What it keeps in memory stays there, as an encrypted project's files must.
    pub fn stays_in_ram(self) -> bool {
        matches!(self, Self::Off | Self::Zram)
    }
}

impl InterconnectClass {
    /// Coarse fallback derived from the legacy `StatusFrame::nvlink` boolean when `interconnect`
    /// is absent on an older node status frame.
    pub fn from_nvlink(nvlink: bool) -> Self {
        if nvlink { Self::NvSwitchFull } else { Self::PcieFast }
    }
}

/// The machine's picture. Without a machine-scope cap, `GET /v1/status` answers identity,
/// version, `swap` and the readiness `receipt` only. With one it answers all of it,
/// and as SSE (`Accept: text/event-stream`) sends the whole frame again whenever it changes. An
/// open stream is not activity.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct StatusFrame {
    /// Shared node status fields flattened at the top level of the JSON frame.
    #[serde(flatten)]
    pub node: NodeStatus,
    pub boot_id: String,
    /// The RFC 7638 thumbprint of this engine's workload key, made at its start and held in memory
    /// only: what its runs' capabilities bind (cl-675).
    pub workload_key: String,
    /// This boot's readiness facts (JSON, base64), which a Hub binds to the leaf it pinned at the
    /// provider's address; empty until measured.
    #[serde(with = "base64_bytes")]
    pub receipt: Vec<u8>,
    /// An idle rental's release, 15 min after its last job; 0: none (a job is queued or running,
    /// or it never releases).
    pub idle_deadline_unix_ms: i64,
    /// When a keepalive last restarted that idle clock, while the clock counts from it (no job ended since); 0: none (cl-1193).
    #[serde(skip_serializing_if = "is_zero_i64")]
    pub kept_alive_unix_ms: i64,
    /// The caller's live runs.
    pub runs: Vec<RunState>,
    /// An update in progress here; none without one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub update: Option<RunState>,
    /// Measured at boot.
    pub gpus: Vec<Gpu>,
    pub hubs: Vec<Hub>,
    /// The caller's held package installations.
    pub environments: Vec<Environment>,
    /// The filesystem holding the machine's store.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub disk: Option<Disk>,
    /// The models the machine's store holds.
    pub models: Vec<Model>,
    /// The direct player endpoint, when the machine listens.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub webrtc: Option<WebRtc>,
    /// The caller's warm set, each with what it holds now.
    pub warm: Vec<WarmItem>,
    /// The engine service's process (not its stable parent, a pod's PID 1).
    pub engine_pid: u32,
    /// While the machine starts: the step it is on, answered before anything else, so a
    /// watcher tells a slow start from none. Absent once it serves.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub booting: Option<Booting>,
    /// Why nothing can run here: it takes no work, and a rental releases itself once nothing works there (cl-977).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub broken: Option<Broken>,
    /// What it does for the caller's runs besides their own work, each once however many wait on it.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub activity: Vec<Operation>,
    /// What it did that took a moment and is over, newest first: a model removed for another (cl-1762). None of it is going.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub finished: Vec<Operation>,
    /// Every root here not ended, every caller's, in acceptance order: what a job sent now waits behind (cl-967). On a stream,
    /// absent: as its last frame said.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub queue: Option<Vec<Queued>>,
    /// Each function's newest runs here, newest first: what its time here stands on (cl-967). On a stream, absent: as its
    /// last frame said.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub times: Option<Vec<Timed>>,
    /// Weights' arrival, bytes a second, once 1 GiB came; 0 before.
    pub link_bytes_per_s: f64,
    /// What its downloads read off its datacenter's NFS drive, which they read before their origin (cl-1282), bytes a second, once
    /// 1 GiB came; 0 before. None: it has no drive.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub drive_bytes_per_s: Option<f64>,
    /// The most GPUs side by side in service: the widest a root runs at.
    pub serving_gpus: u32,
    /// Its GPUs talk over NVLink.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub nvlink: bool,
    /// Probed GPU-to-GPU interconnect class (reported once from startup NVML topology probe).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interconnect: Option<InterconnectClass>,
    /// The most memory the files of one run of an encrypted project may take, which a rental keeps only there (cl-1585). None: they
    /// lie in the project itself, on a person's own computer, or it doesn't say.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub files_memory_bytes: Option<u64>,
    /// None: it doesn't say.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub swap: Option<Swap>,
    /// The caller's lists' items (`PUT /v1/upcoming`, `/v1/prepare`), each as its run stands: ready once it succeeded.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub ahead: Vec<RunState>,
    /// The newest lines of its `machine.log` (at most [`MACHINE_LOG_LINES`] and [`MACHINE_LOG_BYTES`]): its boot, software,
    /// service, GPUs, disk, Hub lease and end, never a run or a project's content. Calcifer keeps them after the machine is
    /// gone (cl-1012). On a stream, absent: as its last frame said.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub machine_log: Option<String>,
    /// Encrypted worker vault scopes present on this machine (`{ scope, locked }`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub vault_scopes: Vec<VaultScopeStatus>,
    /// Non-loopback candidate `host:port` endpoints where peers can reach this machine
    /// (LAN first, then Tailscale/WireGuard CGNAT `100.64.0.0/10`, then optional public address).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reach_addresses: Vec<String>,
}

/// Whether `ip` falls in RFC 6598 CGNAT (`100.64.0.0/10`), used by Tailscale and WireGuard meshes.
pub fn is_tailscale_cgnat(ip: std::net::Ipv4Addr) -> bool {
    let [a, b, ..] = ip.octets();
    a == 100 && (64..=127).contains(&b)
}

/// Dialing priority tier for a candidate `host:port` peer address:
/// `0` = private LAN (RFC 1918 / IPv6 ULA),
/// `1` = Tailscale / WireGuard CGNAT (`100.64.0.0/10`),
/// `2` = public IP or hostname,
/// `3` = loopback or link-local.
pub fn peer_address_rank(address: &str) -> u8 {
    let ip = address
        .parse::<std::net::SocketAddr>()
        .map(|addr| addr.ip())
        .ok()
        .or_else(|| address.parse::<std::net::IpAddr>().ok());
    match ip {
        Some(std::net::IpAddr::V4(v4)) => {
            if v4.is_loopback() || v4.is_link_local() || v4.is_unspecified() {
                3
            } else if v4.is_private() {
                0
            } else if is_tailscale_cgnat(v4) {
                1
            } else {
                2
            }
        }
        Some(std::net::IpAddr::V6(v6)) => {
            if v6.is_loopback() || v6.is_unspecified() || (v6.segments()[0] & 0xffc0) == 0xfe80 {
                3
            } else if (v6.segments()[0] & 0xfe00) == 0xfc00 {
                0
            } else {
                2
            }
        }
        None => 2,
    }
}

/// Orders and deduplicates candidate `host:port` peer endpoints: LAN first, then Tailscale/CGNAT
/// (`100.64.0.0/10`), then public/other addresses, preserving relative order within each tier.
pub fn order_peer_addresses<I, S>(candidates: I) -> Vec<String>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let mut unique = Vec::new();
    for candidate in candidates {
        let addr = candidate.into();
        let trimmed = addr.trim();
        if trimmed.is_empty() {
            continue;
        }
        let owned = if trimmed.len() == addr.len() {
            addr
        } else {
            trimmed.to_owned()
        };
        if !unique.contains(&owned) {
            unique.push(owned);
        }
    }
    unique.sort_by_key(|addr| peer_address_rank(addr));
    unique
}

/// What `cozy machine logs` prints by default: what Calcifer keeps of a machine's own lines (`StatusFrame::machine_log`).
pub const MACHINE_LOG_LINES: u64 = 200;
/// Its kernel-boot lines are about 2 KB.
pub const MACHINE_LOG_BYTES: usize = 64 << 10;

/// The newest `lines` whole lines of `text` (0: all), within `bytes`.
pub fn log_tail(text: &str, lines: u64, bytes: usize) -> &str {
    let mut start = text.len().saturating_sub(bytes);
    while !text.is_char_boundary(start) {
        start += 1;
    }
    if start > 0 {
        start = text[start..].find('\n').map_or(text.len(), |i| start + i + 1);
    }
    let kept = &text[start..];
    if lines == 0 {
        return kept;
    }
    let body = kept.strip_suffix('\n').unwrap_or(kept);
    match body.rmatch_indices('\n').nth(lines as usize - 1) {
        Some((i, _)) => &kept[i + 1..],
        None => kept,
    }
}

/// A root not ended (`StatusFrame::queue`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Queued {
    /// The caller's id for it; empty: another caller's.
    pub run: String,
    /// `<package>/<function>`, as `Timed::function` names it; empty: an encrypted project's run.
    pub function: String,
    pub size: JobSize,
    /// `JobSize::declared` of that size.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub sized: bool,
    /// The widths it may run at, smallest first; none: no GPU.
    pub widths: Vec<u32>,
    /// It gives the machine its width: no count asked, and more than one width.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub chooses: bool,
    /// It left its queue: its executor starts or it runs.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub running: bool,
    /// The GPUs it holds, running.
    pub width: u32,
    /// When it began executing, this machine's clock; 0 before.
    pub started_at_unix_ms: i64,
    /// When its work took its GPUs, this machine's clock: its own claim of them, or, for a root on no GPU of its own (an
    /// orchestrator), its first call's (cl-1107). 0: not yet, or a machine that doesn't say.
    #[serde(skip_serializing_if = "is_zero_i64")]
    pub gpu_at_unix_ms: i64,
    /// It runs on its CPU alone while its GPU work waits to begin: an orchestrator whose calls wait for their weights or a GPU
    /// (cl-1107). All its work is still ahead of it.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub gpu_waits: bool,
    /// The repositories it waits to download, its calls' included.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub models: Vec<String>,
    /// Its weights' bytes still to come, its calls' included.
    pub bytes_left: u64,
    /// Of them, those its machine's NFS drive holds (cl-1282).
    #[serde(skip_serializing_if = "is_zero")]
    pub drive_left: u64,
    /// The caller sent it (cl-1193).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub own: bool,
    /// The computer that sent it, as that computer named itself ([`CLIENT`]); empty: unnamed since this machine started (cl-1193).
    #[serde(skip_serializing_if = "String::is_empty")]
    pub client: String,
    /// How far it is: its latest progress' stage (none for an encrypted project's run), and its step of `steps` (0: none said yet).
    #[serde(skip_serializing_if = "String::is_empty")]
    pub stage: String,
    #[serde(skip_serializing_if = "is_zero")]
    pub step: u64,
    #[serde(skip_serializing_if = "is_zero")]
    pub steps: u64,
    /// Machine GPU indices this run currently holds (empty while queued or on CPU).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gpus: Vec<u32>,
    #[serde(default, skip_serializing_if = "Priority::is_normal", deserialize_with = "priority_or_normal")]
    pub priority: Priority,
}

fn is_zero_i64(n: &i64) -> bool {
    *n == 0
}

/// A function's newest runs here (`StatusFrame::times`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Timed {
    /// `<package>/<function>`, any release.
    pub function: String,
    pub runs: Vec<TimedRun>,
    /// What its newest run here read of each model (cl-967): what a job of it fetches.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reads: Vec<Read>,
}

/// Of one model, the components a function's runs read: their bytes, and of them those this machine lacks now.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Read {
    /// Its repository (`org/name`).
    pub model: String,
    /// `sha256:<hex>` of the header read.
    pub checkpoint: String,
    pub bytes: u64,
    pub missing: u64,
    /// Of `missing`, those its machine's NFS drive holds (cl-1282).
    #[serde(skip_serializing_if = "is_zero")]
    pub drive: u64,
    /// Each component, as runs of the function read it (cl-1104): two boxes of one function may read different ones of a checkpoint,
    /// and a quote of each counts its own (`ModelRef::components`). None: its header isn't here.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub components: Vec<ReadComponent>,
}

/// One component of a checkpoint: its bytes, and of them those this machine lacks now.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ReadComponent {
    pub name: String,
    pub bytes: u64,
    pub missing: u64,
    #[serde(skip_serializing_if = "is_zero")]
    pub drive: u64,
}

impl Read {
    /// Of what it names, the bytes of `components`, of them those missing, and of those the ones on its machine's NFS drive; None
    /// when it doesn't name each of them. None asked: all.
    pub fn of(&self, components: &[String]) -> Option<(u64, u64, u64)> {
        if components.is_empty() || self.components.is_empty() {
            return Some((self.bytes, self.missing, self.drive));
        }
        parts(&self.components, components)
    }
}

/// Of the components `held` names, the bytes of those `asked`, of them those missing, and of those the ones on its machine's NFS drive;
/// None when it doesn't name each of them.
pub fn parts(held: &[ReadComponent], asked: &[String]) -> Option<(u64, u64, u64)> {
    let parts: Vec<&ReadComponent> = held.iter().filter(|part| asked.contains(&part.name)).collect();
    let sum = |of: fn(&ReadComponent) -> u64| parts.iter().map(|part| of(part)).sum();
    (parts.len() == asked.len()).then(|| (sum(|part| part.bytes), sum(|part| part.missing), sum(|part| part.drive)))
}

/// What one completed root took: its width, its size as its input said, its compute, and what it spent putting weights on its
/// GPUs.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TimedRun {
    pub width: u32,
    pub size: JobSize,
    pub ms: f64,
    pub load_ms: f64,
    /// The function's first call on the machine: its plan compiled as it ran (its cold time).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub cold: bool,
}

/// An idle executor's loaded models (`StatusFrame::resident`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(default)]
pub struct Resident {
    /// Their headers, `sha256:<hex>`.
    pub checkpoints: Vec<String>,
    pub gpus: Vec<u32>,
    /// `host` or `gpu`.
    pub level: String,
}

/// A GPU the driver held back for most of a run that loaded it, for heat (thermal or hardware slowdown, cl-913) or at a power
/// limit its host set under the card's default (cl-1161): what that run's readings measured, until a later loaded run there runs
/// at full speed.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(default)]
pub struct GpuHeat {
    pub gpu: u32,
    /// The share of its busy readings under that limit, 0 to 1.
    pub share: f32,
    /// Its busy time those readings cover.
    pub busy_ms: u64,
    pub sm_mhz_mean: u32,
    pub sm_mhz_limit: u32,
    pub temperature_max_c: u32,
    /// The driver's limits it saw (`hw_thermal`, `sw_thermal`, `hw_slowdown`, `power_cap`, ...).
    pub throttles: Vec<String>,
    /// The run it was measured in, by this machine's id.
    pub run: String,
    pub at_unix_ms: i64,
    /// Its readings were recorded ones a test replays (`machine.gpu_samples`), not this GPU's own.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub replayed: bool,
    /// Held at a power limit, not heat: the limit the driver enforced and the card's default, in W; 0: heat.
    #[serde(skip_serializing_if = "is_zero_u32")]
    pub power_limit_w: u32,
    #[serde(skip_serializing_if = "is_zero_u32")]
    pub power_default_w: u32,
}

/// Weights arriving or a package's environment built for runs: one per repository or package, however many runs wait on it
/// (cl-1205). A run waiting on one names it by `id` (`Progress::waiting_on`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Operation {
    /// The same for as long as it lasts: its kind and subject.
    pub id: String,
    /// `download` or `install`; of what's over (`StatusFrame::finished`), `remove` (a model) or `clear` (caches and old results), whose
    /// `bytes_done` were freed.
    pub kind: String,
    /// The model's repository (or provider source), or the package.
    pub subject: String,
    /// A download's release and components (none: the whole checkpoint), what its runs fetch of it together: read by
    /// `cozy machine show` and the page's download row.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub release: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub components: Vec<String>,
    /// Of a model that was removed: which lane of its release went, and comes again if it's wanted back.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub lane: String,
    /// Where it is, in words; empty when only its bytes say.
    pub stage: String,
    /// Bytes fetched of those it has to fetch (0: unknown), never what was here already: a download's each object once, however
    /// many runs wait on it.
    pub bytes_done: u64,
    pub bytes_total: u64,
    /// What of it was here already (shared with another model, or pulled before).
    pub bytes_here: u64,
    /// Its bytes a second over its last 10 s, once a second of them is seen.
    pub bytes_per_s: f64,
    /// The seconds its bytes still take at that rate; none before it has one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eta_s: Option<i64>,
    pub started_at_unix_ms: i64,
    /// When it was over (`StatusFrame::finished`).
    #[serde(skip_serializing_if = "is_zero_i64")]
    pub ended_at_unix_ms: i64,
    /// When a run last read the model that was removed (0: another kind).
    #[serde(skip_serializing_if = "is_zero_i64")]
    pub used_ms: i64,
    /// The runs waiting on it, by the caller's ids: a call's root, the run its caller knows. Only the caller's own.
    pub runs: Vec<String>,
    /// The runs waiting on it the caller can't read (another project's, another client's), counted: a download or an install is the
    /// machine's, listed to every caller (cl-1205, cl-1218; Paul: packages and models are machine-wide, projects isolate files and runs).
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub unnamed: u32,
}

/// Why nothing can run on a machine (`StatusFrame::broken`, cl-977). `code` is the state: `stuck_in_driver`, the engine
/// before this one can't exit (it is in `stuck`) and a fresh process can't open its GPUs; Calcifer's own, for a rental that
/// hasn't answered since an update restarted it, `silent_after_update`, or whose key is gone from this computer, `key_lost`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(default)]
pub struct Broken {
    pub code: String,
    pub message: String,
}

/// `StuckProcess::command` of the engine before a machine's own that can't exit (cl-977): a word of the engine's, not a process's, so
/// it is shown where commands aren't.
pub const STUCK_ENGINE: &str = "the engine before this one";

/// A killed process in uninterruptible sleep (`D`: a driver after an Xid, a hung network
/// filesystem): it exits once that wait ends.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(default)]
pub struct StuckProcess {
    pub pid: u32,
    pub command: String,
    /// The kernel function it sleeps in; empty when the kernel hides it.
    pub wchan: String,
    /// When it was killed.
    pub since_unix_ms: i64,
    /// Its resident host memory then.
    pub resident_bytes: u64,
    /// The GPUs (by index) out of service while it holds their memory, nothing placed on them until it exits (cl-935).
    pub gpus: Vec<u32>,
    /// What the driver showed it holding on them.
    pub gpu_bytes: u64,
}

/// A starting machine's step and a counter that advances as it moves.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Booting {
    pub step: String,
    pub progress: u64,
    /// How long it has been on `step`: a start whose step stops moving is told from a slow one (cl-1066). None: an older machine.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub on_step_ms: Option<u64>,
}

/// The direct player endpoint: its port, the addresses to dial and its DTLS fingerprint.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WebRtc {
    /// The listener; a persistent machine keeps it across restarts.
    pub port: u32,
    /// host:port to dial: own interfaces, or the provider's mapping.
    pub addresses: Vec<String>,
    /// SHA-256 hex of the certificate its DTLS presents.
    pub fingerprint: String,
    /// Why no address is reported (a malformed mapping).
    pub unavailable_reason: String,
}

/// A repository the store holds: its bytes and checkpoints.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Model {
    /// org/name; org "local" is a local alias.
    // The supported machine protocol still names this field repository.
    #[serde(rename = "repository")]
    pub model: String,
    /// Everything this repository reaches.
    pub total_bytes: u64,
    /// Reached by no other held repository.
    pub unique_bytes: u64,
    /// When a run last read one of its checkpoints, or it came (Unix ms); 0 from an older machine.
    pub used_ms: i64,
    pub checkpoints: Vec<Checkpoint>,
}

/// One of a held model's checkpoints: its release, lane, precision and header.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Checkpoint {
    /// Empty for a local alias or a commit by hash.
    pub release: String,
    /// Its commit's lane label.
    pub lane: String,
    /// Its header's precision family (`int8`, `bf16`, …).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub precision: String,
    /// `sha256:<hex>` of its header.
    pub manifest: String,
    /// `model`, `lora`, or `unknown`; empty from older machines.
    pub role: String,
    /// Whether every object in the header's closure is cached. None from older machines, and while the folder of shared models that may
    /// have it (`machine.base_store`) isn't there or doesn't answer.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub complete: Option<bool>,
    /// `sha256:<hex>` of its tree, as a Hub card names the checkpoint.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub tree: String,
    /// Its closure's bytes, and of them those held.
    pub bytes: u64,
    pub held_bytes: u64,
    /// Of those held, the ones that may go for a download (`Disk::reclaimable_bytes` has them): no room for a call that reads this one.
    #[serde(skip_serializing_if = "is_zero")]
    pub going_bytes: u64,
    /// Of those not held, the ones its machine's NFS drive holds (cl-1282).
    #[serde(skip_serializing_if = "is_zero")]
    pub drive_bytes: u64,
    /// Of one held in part, each component: a call that reads one of them fetches what that one lacks (cl-1763). None: it is complete,
    /// or its machine is older.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub components: Vec<ReadComponent>,
}

/// Concise per-GPU residency & preemption summary carried on [`Gpu`] in [`StatusFrame`]
/// (`cl-1443`) so Calcifer can price warm Tier 0/1/2 interactive placement accurately.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct GpuResidencySummary {
    pub nvml_free_bytes: u64,
    pub varena_reclaimable_bytes: u64,
    pub varena_pinned_bytes: u64,
    pub nccl_comm_bytes: u64,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub warm_models: Vec<String>,
}

/// One GPU, as measured at boot: identity, memory, driver and family.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Gpu {
    pub index: u32,
    pub name: String,
    pub uuid: String,
    pub pci_bus_id: String,
    pub memory_bytes: u64,
    pub driver: String,
    /// The tensor-core row by compute capability ("sm90"); empty: unread.
    pub family: String,
    /// discrete, coherent (GH200, GB200), unified (GB10); empty: unread.
    pub memory_class: String,
    /// The most of `memory_bytes` this machine uses (`machine.gpu_memory_limit`); 0: all of it.
    pub memory_limit_bytes: u64,
    /// It drives a display now: a run on it slows the screen (cl-796, cl-897).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub display: bool,
    /// The engine's page accounting of its memory manager on it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory: Option<GpuMemory>,
    /// Why nothing is placed on it now (cl-935): its memory held by a process stuck in the kernel, or in use at the
    /// machine's start by processes it doesn't run. Empty: in service.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub out_of_service: String,
    /// True when this GPU can admit a 0 ms Tier 1 interactive co-resident call (`cl-1443`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub tier1_capable: bool,
    /// Estimated Tier 2 cooperative step-boundary yield latency in ms when busy (`cl-1443`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tier2_yield_eta_ms: Option<u64>,
    /// Latest authoritative residency & VRAM/communicator summary (`cl-1443`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residency: Option<GpuResidencySummary>,
}

/// What a machine's NVIDIA GPUs are doing now (`path::GPUS`, cl-1100): one reading each; none from a machine without one.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(default)]
pub struct GpuUse {
    pub at_unix_ms: i64,
    pub gpus: Vec<GpuReading>,
}

/// One GPU's reading: the share of its last sample period a kernel ran (`nvidia-smi`'s GPU-Util), and its memory in use, every
/// process's. Since cl-1191 also its memory's total, its power draw against the limit its driver enforces, its temperature, its SM
/// clock against its most, and the limits holding that clock back now; a machine from before reads none of them (0, none, empty),
/// and a driver that doesn't say one leaves it out.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(default)]
pub struct GpuReading {
    pub index: u32,
    pub busy_percent: u32,
    pub memory_used_bytes: u64,
    pub memory_total_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub power_w: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub power_limit_w: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature_c: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sm_mhz: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sm_mhz_max: Option<u32>,
    /// `power_cap` (at its power limit), `sw_thermal` and `hw_thermal` (slowed to cool), `hw_slowdown` (the board's own brake, for
    /// heat or power), `power_brake` (an outside power brake).
    pub throttles: Vec<String>,
}

/// A GPU's page accounting, as its memory manager holds it now.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GpuMemory {
    /// What it may allocate: the card or its limit, less its own context and the reserved pool.
    pub capacity_bytes: u64,
    /// `capacity_bytes` less what it allocated.
    pub free_bytes: u64,
    /// Bytes no cozy process holds (another app's), as its last reading measured them.
    pub foreign_bytes: u64,
    /// Allocated to live processes.
    pub allocated_bytes: u64,
    pub processes: Vec<ProcessMemory>,
}

/// One process's allocated memory on a GPU.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProcessMemory {
    pub pid: u32,
    /// Its executor group (plan and lane).
    pub executor: String,
    pub bytes: u64,
}

/// A Hub this machine is registered with.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Hub {
    pub origin: String,
    /// This machine's worker id there.
    pub machine_id: String,
}

/// A held package installation: package, release, functions, Runtime and level.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Environment {
    /// [`Source::Installation`] names it.
    pub installation: String,
    pub package: String,
    pub release: String,
    pub entrypoints: Vec<String>,
    /// The gpu-worker installed in it.
    pub runtime: String,
    /// What it holds now (as [`WarmItem::holds`]), in a warm set or not.
    pub level: String,
    /// What its runs are told of the Runtime pair it holds (one of the machine's it did not take,
    /// and why); empty for nothing.
    pub warning: String,
    /// The Hub origin a published installation came from; empty for local code.
    pub hub: String,
    /// Local code's manifest (`sha256:<hex>`) it was installed from; empty for a release.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub manifest: String,
    /// Each of its functions as the machine times and packs it.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub functions: Vec<HeldFunction>,
}

/// One function of an installation (`Environment::functions`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct HeldFunction {
    pub entrypoint: String,
    /// Its runs' key in `StatusFrame::times`.
    pub timed_as: String,
    /// Its widths with no GPU count asked, smallest first; none: it holds no GPU.
    pub widths: Vec<u32>,
}

/// The filesystem holding the store: its size, free bytes and what fills it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Disk {
    pub total_bytes: u64,
    pub free_bytes: u64,
    /// What fills it, as the machine's last sweep measured (0 before one, or from an older
    /// machine): its TensorFS store; its package environments with what they added to uv's
    /// cache; its Runtime pair, kernels and toolchain; its runs' files, inputs and outputs. The rest is other.
    pub models_bytes: u64,
    pub environments_bytes: u64,
    pub runtime_bytes: u64,
    pub runs_bytes: u64,
    /// What TensorFS keeps free and no download writes into (cl-1175): 2% of a rental's disk, 50 GB of a person's own computer's
    /// (cl-1762); 0 from an older machine.
    pub reserve_bytes: u64,
    /// What its store could free for a download: models no process holds and nothing queued or running uses, never one an
    /// executor has open (cl-1175); on a person's own computer, where no model goes for another unasked, only what nothing keeps
    /// (cl-1762). 0 from an older machine.
    pub reclaimable_bytes: u64,
    /// The most its models may take in all, as the person whose computer it is set it (`machine.models_budget`); 0: not set. What it
    /// allows is in `reserve_bytes`: what's still free once they take that much.
    pub budget_bytes: u64,
}

impl Disk {
    /// Its budget, where that's what keeps models out before the disk does.
    pub fn tight_budget(&self) -> Option<u64> {
        Some(self.budget_bytes).filter(|most| *most > 0 && self.reserve_bytes > crate::room::KEPT_FREE)
    }

    /// What a download leaves free here, whatever its budget allows.
    pub fn leaves(&self) -> u64 {
        if self.tight_budget().is_some() { crate::room::KEPT_FREE } else { self.reserve_bytes }
    }

    /// The bytes a download may take here (cl-1175): free past the reserve, with what the store could free.
    pub fn room(&self) -> u64 {
        (self.free_bytes + self.reclaimable_bytes).saturating_sub(self.reserve_bytes)
    }

    /// What a download of `bytes` lacks here, after all the store could free: below the reserve, what's missing of that too. 0: it fits.
    pub fn lacks(&self, bytes: u64) -> u64 {
        if bytes == 0 { 0 } else { self.reserve_bytes.saturating_add(bytes).saturating_sub(self.free_bytes + self.reclaimable_bytes) }
    }

    /// The room for downloads its usual models need, when it has less (cl-1175, cl-1100): a model the size of its `biggest`, and a tenth
    /// of the disk. None: it has room, or doesn't say.
    pub fn short_of(&self, biggest: u64) -> Option<u64> {
        let needs = biggest.max(self.total_bytes / 10);
        let room = (self.free_bytes + self.reclaimable_bytes).saturating_sub(self.leaves());
        (self.total_bytes > 0 && room < needs).then_some(needs)
    }
}

// ---- Vault sync -----------------------------------------------------------------------------

/// Optional header naming the keybag generation for a `PUT /v1/vaults/{vault_id}/blobs/{blob_id}` upload.
pub const VAULT_GENERATION_HEADER: &str = "cozy-vault-generation";

/// Summary of one encrypted project vault held by a peer machine (`GET /v1/vaults`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct VaultSummary {
    /// Opaque 64-hex-char vault identifier (`sha256("cozy-vault-id/1\0" || project_id)`).
    pub vault_id: String,
    /// Highest monotonic keybag generation accepted for this vault (0 if no keybag stored yet).
    pub generation: u64,
    /// Supports publishing an entire replacement generation in one transaction.
    pub atomic_rotation: bool,
    /// Highest CRDT log sequence number stored for this vault (0 if empty).
    pub latest_seq: u64,
    /// Total ciphertext bytes held for this vault (keybag + log envelopes + blobs).
    pub bytes: u64,
    /// Last modification timestamp in Unix milliseconds.
    pub updated_at_ms: i64,
}

/// `GET /v1/vaults`: encrypted vaults held by this machine and its ciphertext storage quota.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct VaultList {
    pub vaults: Vec<VaultSummary>,
    pub used_bytes: u64,
    pub quota_bytes: u64,
}

/// `PUT /v1/vaults/{vault_id}/keybag` response.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct VaultKeybagAck {
    pub vault_id: String,
    pub generation: u64,
    pub bytes: u64,
}

/// One encrypted CRDT log envelope accepted by `POST /v1/vaults/{vault_id}/log` and replayed by
/// `GET /v1/vaults/{vault_id}/log`. The machine never decrypts or inspects `ciphertext`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct VaultLogEnvelope {
    /// Deterministic `hex(sha256(nonce || ciphertext_with_tag))` used for idempotent deduplication.
    pub envelope_id: String,
    /// Positive keybag generation that sealed this envelope (`>= 1`).
    pub generation: u64,
    /// `"delta"` or `"snapshot"`.
    pub kind: String,
    /// 12-byte AES-256-GCM nonce encoded as 24 lowercase hex characters.
    pub nonce: String,
    /// Standard base64-encoded AES-256-GCM ciphertext with 16-byte authentication tag.
    pub ciphertext: String,
}

/// Atomic publication of a replacement generation after uploading its ciphertext blobs.
/// The peer can verify completeness of the opaque manifest without the project keys.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VaultRotation {
    /// The id of the last entry of the log it replaces. None: that log has no entry.
    pub last_entry: Option<String>,
    /// The encrypted portable keybag, preserving its exact JSON bytes.
    pub keybag: String,
    /// The `ETag` of the keybag it replaces.
    #[serde(default)]
    pub replaces: String,
    pub snapshot: VaultLogEnvelope,
    pub blob_ids: Vec<String>,
}

/// One sequenced log entry returned by `GET /v1/vaults/{vault_id}/log?after={seq}`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct VaultLogEntry {
    pub seq: u64,
    #[serde(flatten)]
    pub envelope: VaultLogEnvelope,
    pub received_at_ms: i64,
}

/// `POST /v1/vaults/{vault_id}/log` response.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct VaultLogAppendAnswer {
    pub seq: u64,
    pub envelope_id: String,
    /// `true` if newly appended; `false` if deduplicated on an existing `envelope_id`.
    pub created: bool,
}

/// `GET /v1/vaults/{vault_id}/log?after={seq}&limit={n}` response.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct VaultLogBatch {
    pub entries: Vec<VaultLogEntry>,
    pub latest_seq: u64,
    pub has_more: bool,
}

/// `POST /v1/vaults/{vault_id}/blobs/held` request.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct VaultBlobsHeldRequest {
    pub blob_ids: Vec<String>,
}

/// `POST /v1/vaults/{vault_id}/blobs/held` response.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct VaultBlobsHeldAnswer {
    /// Subset of requested `blob_ids` currently held whole by this vault, in request order.
    pub held: Vec<String>,
}

/// `PUT /v1/vaults/{vault_id}/blobs/{blob_id}` response.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct VaultBlobPutAnswer {
    pub blob_id: String,
    pub generation: u64,
    pub bytes: u64,
    pub created: bool,
}

/// `DELETE /v1/vaults/{vault_id}/generations/{generation}` response.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct VaultGenerationPurgeAnswer {
    pub vault_id: String,
    pub generation: u64,
    pub deleted_envelopes: u64,
    pub deleted_blobs: u64,
    pub freed_bytes: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// xs-282: a LoRA's weight is `strength`. A run kept from before still says `scale`, and is passed on as it is so the
    /// machine refuses it rather than run it at another weight.
    #[test]
    fn adapter_weight_is_strength_and_a_kept_scale_travels_to_be_refused() {
        let now = Adapter { model: "a/look".into(), strength: "0.8".into(), ..Default::default() };
        let wire = serde_json::to_value(&now).unwrap();
        assert_eq!((&wire["strength"], wire.get("scale")), (&serde_json::json!("0.8"), None));
        let kept: Adapter = serde_json::from_value(serde_json::json!({"model": "a/look", "scale": "0.8"})).unwrap();
        assert_eq!((kept.strength.as_str(), kept.retired_scale.as_deref()), ("", Some("0.8")));
        assert_eq!(serde_json::to_value(&kept).unwrap()["scale"], "0.8");
    }

    #[test]
    fn status_frame_executor_backend_serde_is_wire_backward_compatible() {
        // Older machines omit `executor_backend`; it must deserialize cleanly as empty string.
        let legacy_json = serde_json::json!({
            "worker_id": "w-legacy",
            "version": "0.28.0",
            "phase": "ready"
        });
        let legacy: StatusFrame = serde_json::from_value(legacy_json).unwrap();
        assert_eq!(legacy.node.worker_id, "w-legacy");
        assert!(legacy.node.executor_backend.is_empty());

        // Empty `executor_backend` is omitted on the wire.
        let default_wire = serde_json::to_value(&legacy).unwrap();
        assert!(default_wire.get("executor_backend").is_none());

        // `"strassen"` and `executor_sha256` serialize and round-trip faithfully.
        let strassen = StatusFrame {
            node: NodeStatus {
                worker_id: "w-strassen".into(),
                version: "0.29.0-dev".into(),
                phase: NodePhase::Ready,
                executor_backend: "strassen".into(),
                executor_sha256: "a".repeat(64),
                ..Default::default()
            },
            ..Default::default()
        };
        let wire = serde_json::to_value(&strassen).unwrap();
        assert_eq!(wire["executor_backend"], "strassen");
        assert_eq!(wire["executor_sha256"], "a".repeat(64));
        let parsed: StatusFrame = serde_json::from_value(wire).unwrap();
        assert_eq!(parsed.node.executor_backend, "strassen");
        assert_eq!(parsed.node.executor_sha256, "a".repeat(64));
    }

    #[test]
    fn order_peer_addresses_prioritizes_lan_then_tailscale_then_public_and_dedups() {
        assert!(is_tailscale_cgnat(std::net::Ipv4Addr::new(100, 64, 0, 1)));
        assert!(is_tailscale_cgnat(std::net::Ipv4Addr::new(100, 127, 255, 254)));
        assert!(!is_tailscale_cgnat(std::net::Ipv4Addr::new(100, 63, 255, 255)));
        assert!(!is_tailscale_cgnat(std::net::Ipv4Addr::new(100, 128, 0, 1)));

        let ordered = order_peer_addresses([
            "203.0.113.10:8443",
            "100.88.12.34:8443",
            "192.168.1.50:8443",
            "127.0.0.1:8443",
            "100.88.12.34:8443",
            "10.0.0.5:8443",
            "desktop.example.com:8443",
            "  ",
            "192.168.1.50:8443",
        ]);
        assert_eq!(
            ordered,
            vec![
                "192.168.1.50:8443",
                "10.0.0.5:8443",
                "100.88.12.34:8443",
                "203.0.113.10:8443",
                "desktop.example.com:8443",
                "127.0.0.1:8443",
            ]
        );
    }

    #[test]
    fn status_frame_reach_addresses_roundtrips_and_omits_when_empty() {
        let empty = StatusFrame::default();
        let wire_empty = serde_json::to_value(&empty).unwrap();
        assert!(wire_empty.get("reach_addresses").is_none());

        let with_addrs = StatusFrame {
            reach_addresses: vec!["192.168.1.50:8443".into(), "100.88.12.34:8443".into()],
            ..Default::default()
        };
        let wire = serde_json::to_value(&with_addrs).unwrap();
        assert_eq!(
            wire["reach_addresses"],
            serde_json::json!(["192.168.1.50:8443", "100.88.12.34:8443"])
        );
        let parsed: StatusFrame = serde_json::from_value(wire).unwrap();
        assert_eq!(parsed.reach_addresses, with_addrs.reach_addresses);
    }

    #[test]
    fn artifact_lease_wire_roundtrip() {
        let req = ArtifactLeaseRequest {
            artifact: Some(format!("artifact:sha256:{}", "a".repeat(64))),
            ttl_secs: Some(600),
            ..Default::default()
        };
        let wire = serde_json::to_value(&req).unwrap();
        assert!(wire.get("lease_id").is_none());
        assert!(wire.get("index").is_none());
        let parsed: ArtifactLeaseRequest = serde_json::from_value(wire).unwrap();
        assert_eq!(parsed, req);

        let lease = ArtifactLease {
            id: "lease-123".into(),
            artifact: format!("artifact:sha256:{}", "a".repeat(64)),
            digest: format!("sha256:{}", "a".repeat(64)),
            length: 4096,
            expires_at_ms: 1_700_000_900_000,
        };
        let lease_wire = serde_json::to_value(&lease).unwrap();
        let parsed_lease: ArtifactLease = serde_json::from_value(lease_wire).unwrap();
        assert_eq!(parsed_lease, lease);
    }

    /// A build before cl-1607 wrote a priority only for `interactive`, in the same word: what it stored or sends reads as it is.
    #[test]
    fn a_priority_is_said_only_when_it_is_not_normal() {
        let said = |priority| serde_json::to_value(RunSpec { priority, ..Default::default() }).unwrap().get("priority").cloned();
        assert_eq!(said(Priority::Normal), None);
        assert_eq!(said(Priority::Interactive), Some("interactive".into()));
        assert_eq!(said(Priority::Batch), Some("batch".into()));
        assert_eq!(serde_json::from_str::<RunSpec>("{}").unwrap().priority, Priority::Normal);
        assert!(Priority::Batch < Priority::Normal && Priority::Normal < Priority::Interactive);
        // A run's record is read whole, whatever word it has: release candidates of 0.30.0 had two others, and a newer cozy may have more.
        fn later<T: Serialize + serde::de::DeserializeOwned + Default>() -> T {
            let mut said = serde_json::to_value(T::default()).unwrap();
            said["priority"] = "later".into();
            serde_json::from_value(said).unwrap()
        }
        assert_eq!([later::<RunSpec>().priority, later::<EstimateJob>().priority, later::<Queued>().priority], [Priority::Normal; 3]);
        let read = |word: &str| serde_json::from_value::<Outcome>(serde_json::json!({"status": "succeeded", "gpu_width": 2, "priority": word})).unwrap();
        for (word, priority) in [("later", None), ("speculative", Some(Priority::Batch)), ("batch", Some(Priority::Batch)), ("background", Some(Priority::Normal)), ("normal", Some(Priority::Normal)), ("interactive", Some(Priority::Interactive))] {
            assert_eq!(read(word), Outcome { status: "succeeded".into(), gpu_width: Some(2), priority, ..Default::default() });
        }
    }

    #[test]
    fn gpu_indices_omit_when_empty_and_roundtrip_when_set() {
        let state = RunState::default();
        assert!(serde_json::to_value(&state).unwrap().get("gpus").is_none());
        let state_with_gpus = RunState { gpus: vec![0, 1], ..Default::default() };
        let wire = serde_json::to_value(&state_with_gpus).unwrap();
        assert_eq!(wire["gpus"], serde_json::json!([0, 1]));
        assert_eq!(serde_json::from_value::<RunState>(wire).unwrap().gpus, vec![0, 1]);

        let readiness = Readiness::default();
        assert!(serde_json::to_value(&readiness).unwrap().get("gpus").is_none());
        let loading = Readiness { stage: "loading".into(), gpus: vec![1], ..Default::default() };
        let wire = serde_json::to_value(&loading).unwrap();
        assert_eq!(wire["gpus"], serde_json::json!([1]));
        assert_eq!(serde_json::from_value::<Readiness>(wire).unwrap().gpus, vec![1]);

        let queued = Queued::default();
        assert!(serde_json::to_value(&queued).unwrap().get("gpus").is_none());
        let running = Queued { running: true, width: 2, gpus: vec![0, 1], ..Default::default() };
        let wire = serde_json::to_value(&running).unwrap();
        assert_eq!(wire["gpus"], serde_json::json!([0, 1]));
        assert_eq!(serde_json::from_value::<Queued>(wire).unwrap().gpus, vec![0, 1]);

        let outcome = Outcome::default();
        assert!(serde_json::to_value(&outcome).unwrap().get("gpu_width").is_none());
        let outcome_1 = Outcome { status: "succeeded".into(), gpu_width: Some(1), ..Default::default() };
        let wire = serde_json::to_value(&outcome_1).unwrap();
        assert_eq!(wire["gpu_width"], serde_json::json!(1));
        assert_eq!(serde_json::from_value::<Outcome>(wire).unwrap().gpu_width, Some(1));
    }

    #[test]
    fn dev_source_file_includes_strassen_kernels_spec_pins_cmake_and_headers() {
        for required in [
            DEV_BUILD_SETTINGS,
            "crates/strassen-kernels/csrc/include/strassen_kernels_abi.h",
            "crates/strassen-kernels/UPSTREAM-PINS.toml",
            "crates/strassen-kernels/TOOLCHAIN-PINS.toml",
            "crates/strassen-kernels/kernel-pins.toml",
            "TOOLCHAIN-PINS.toml",
            "kernel-pins.toml",
            "crates/strassen-kernels/CMakeLists.txt",
            "crates/strassen-kernels/CMakePresets.json",
            "crates/strassen-kernels/cmake/verify_sidecar.cmake",
            "crates/strassen-kernels/cmake/check_ptxas_spills.cmake",
            "crates/strassen-kernels/csrc/include/cuda_common.cuh",
            "crates/strassen-kernels/csrc/ptx/mma_sm80.hpp",
            "crates/strassen-kernels/codegen/Cargo.toml",
            "crates/strassen-kernels/codegen/src/lib.rs",
            "scripts/ci/kernel-spill-allowlist.txt",
        ] {
            assert!(dev_source_file(required), "dev_source_file must include `{required}`");
        }
        assert!(!dev_source_file("crates/strassen-kernels/target/debug/foo.rs"));
        assert!(!dev_source_file("web/app/package.json"));
        assert!(!dev_source_file(".cargo/credentials.toml") && !dev_source_file("crates/api/.cargo/config.toml"));
    }
}
