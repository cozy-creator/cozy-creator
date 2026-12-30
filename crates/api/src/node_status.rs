//! Shared wire contract for node status reported by Engine (`api::machine::StatusFrame`)
//! and surfaced by Calcifer (`api::calcifer::MachineStatus`).
//!
//! Both envelopes embed `#[serde(flatten)] pub node: NodeStatus`, keeping the wire JSON flat
//! while eliminating field drift between machine and controller APIs.
use std::fmt;

use serde::{Deserialize, Serialize};

/// Wire protocol version for the shared [`NodeStatus`] contract.
pub const NODE_PROTOCOL_VERSION: u32 = 1;

/// Capability tokens advertised in [`NodeStatus::capabilities`].
pub mod node_cap {
    /// Batch admission writes small carried objects (`RunBatch::objects`).
    pub const CARRIED_OBJECTS: &str = "carried_objects";
    /// Accepts many whole objects in one `PUT /v1/objects` request.
    pub const OBJECTS_BATCH: &str = "objects_batch";
    /// Accepts development source updates for remote building on this node.
    pub const REMOTE_BUILD: &str = "remote_build";
    /// Serves the direct WebRTC player endpoint.
    pub const WEBRTC_PLAYER: &str = "webrtc_player";
    /// Supports vault sync operations.
    pub const VAULT_SYNC: &str = "vault_sync";
    /// Supports lease-aware zero-round-trip remote artifact retention (`POST /v1/artifacts/lease`, `DELETE /v1/artifacts/lease/{id}`).
    pub const REMOTE_ARTIFACTS_V1: &str = "remote_artifacts_v1";
    /// Accepts fingerprint-bound capabilities (`m = sha256:<leaf_der>`) and emits RFC 7231 `Date` on every response.
    pub const FINGERPRINT_AUTH_V1: &str = "fingerprint_auth_v1";
    /// Supports encrypted-at-rest worker vaults (`POST /v1/unlock`, `/v1/lock`, `/v1/vault-scopes/*`,
    /// `POST /v1/outputs/saved`, and `Cozy-Project-Scope` project-boundary isolation).
    pub const SEALED_VAULT_V1: &str = "sealed_vault_v1";
    /// Supports canonical `cozy.package/1` install cards (`functions`, object `prompt` specs, `slot`).
    pub const PACKAGE_V1: &str = "package_v1";
    /// Fetches and checks a build of the open RC itself, asked for by its version (`engine` of an update).
    pub const RC_BUILDS_V1: &str = "rc_builds_v1";
    /// Runs as it was started (`cozy machine serve --fixed-build`): it takes no update.
    pub const FIXED_BUILD: &str = "fixed_build";
    /// Knows `Priority`, `batch` too, and takes a word it doesn't know for `normal`.
    pub const PRIORITIES_V1: &str = "priorities_v1";
}

/// Lifecycle phase of a node.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum NodePhase {
    Booting,
    Ready,
    Releasing,
    #[default]
    #[serde(other)]
    Unknown,
}

impl NodePhase {
    /// The canonical wire spelling of this phase.
    pub fn as_str(self) -> &'static str {
        match self {
            NodePhase::Booting => "booting",
            NodePhase::Ready => "ready",
            NodePhase::Releasing => "releasing",
            NodePhase::Unknown => "unknown",
        }
    }

    /// Whether this phase is a recognized lifecycle state (not [`NodePhase::Unknown`]).
    pub fn is_known(self) -> bool {
        self != NodePhase::Unknown
    }
}

impl fmt::Display for NodePhase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Trust tier of an authorized peer machine.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum PeerTier {
    /// Compute-only peer: may execute runs, never sync encrypted project vaults.
    #[default]
    Compute,
    /// Trusted personal peer: may execute runs, sync encrypted project vaults, and ask for `Priority::Interactive`.
    VaultPeer,
    /// A peer tier this reader does not know.
    #[serde(other)]
    Unknown,
}

impl PeerTier {
    /// The canonical wire spelling of this trust tier.
    pub fn as_str(self) -> &'static str {
        match self {
            PeerTier::Compute => "compute",
            PeerTier::VaultPeer => "vault_peer",
            PeerTier::Unknown => "unknown",
        }
    }

    /// Whether this tier is a recognized trust level (not [`PeerTier::Unknown`]).
    pub fn is_known(self) -> bool {
        self != PeerTier::Unknown
    }

    /// Whether peers at this tier are permitted to sync encrypted project vaults.
    pub fn allows_vault_sync(self) -> bool {
        self == PeerTier::VaultPeer
    }
}

impl fmt::Display for PeerTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Shared node status fields flattened onto both [`crate::machine::StatusFrame`] and
/// [`crate::calcifer::MachineStatus`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(default)]
pub struct NodeStatus {
    /// Shared status protocol version ([`NODE_PROTOCOL_VERSION`]); 0 from older nodes.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub protocol_version: u32,
    pub worker_id: String,
    /// This machine's release.
    pub version: String,
    /// The commit its `cozy` binary was built from.
    #[serde(default)]
    pub commit: String,
    /// Its binary arrived by a dev update, not a release.
    #[serde(default)]
    pub dev: bool,
    /// Capability tokens advertised by this node (`node_cap::*`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub capabilities: Vec<String>,
    /// Native executor backend advertised by this machine (`"strassen"`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub executor_backend: String,
    /// SHA-256 hex digest of the active executor binary/bundle on this machine.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub executor_sha256: String,
    /// SHA-256 hex digest of the running Engine binary on a development rental.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub engine_sha256: String,
    /// Verified Strassen CUDA kernel sidecar ABI schema hash (`0x{:016x}`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sidecar_schema_hash: Option<String>,
    /// Lowercase 64-hex SHA-256 digest of the active on-disk/loaded Strassen kernel sidecar library.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sidecar_sha256: Option<String>,
    /// It stays the same machine wherever it runs, and keeps what projects have there.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub keeps_projects: bool,
    /// `os/arch`.
    pub platform: String,
    /// Distribution and kernel major.minor (`Ubuntu 24.04 (6.8)`); empty when unread.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub os_release: String,
    /// Memory the node may use in bytes: its host's, or less where a container's limit is; 0 when unread.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub memory_bytes: u64,
    pub phase: NodePhase,
    /// When the node started, Unix ms.
    #[serde(default)]
    pub started_at_ms: i64,
    /// `shared` or `dedicated` (`machine.mode`); empty from an older machine.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub mode: String,
    /// The oldest NVIDIA driver this machine's kernels run on; empty: no GPU stack.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub driver_floor: String,
    /// Why a GPU of this computer is not among `gpus`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gpu_problems: Vec<String>,
    /// Killed processes stuck in the kernel.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stuck: Vec<crate::machine::StuckProcess>,
    /// Idle executors' loaded models in GPU VRAM or host RAM.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub resident: Vec<crate::machine::Resident>,
    /// GPUs held back for heat or at a power limit most of their last loaded run.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub heat: Vec<crate::machine::GpuHeat>,
    /// SSH sessions open on this node now.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub ssh_sessions: u32,
    /// Bytes of held models together, shared content counted once.
    #[serde(default)]
    pub models_bytes: u64,
}

impl NodeStatus {
    /// Whether this node advertises capability `cap` (`node_cap::*`).
    pub fn has_capability(&self, cap: &str) -> bool {
        self.capabilities.iter().any(|c| c == cap)
    }
}

fn is_zero_u32(n: &u32) -> bool {
    *n == 0
}

fn is_zero_u64(n: &u64) -> bool {
    *n == 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        calcifer::{EtaBasis, ItemStatus, MachineKind, MachineStatus, Status, VideoSegmentStatus},
        machine::{Basis, StatusFrame, WarmLevel},
    };

    #[test]
    fn status_frame_and_machine_status_serialize_flat_top_level_node_keys() {
        let node = NodeStatus {
            protocol_version: NODE_PROTOCOL_VERSION,
            worker_id: "w-1".into(),
            version: "0.29.0".into(),
            commit: "abc1234".into(),
            dev: true,
            capabilities: vec![
                node_cap::CARRIED_OBJECTS.into(),
                node_cap::OBJECTS_BATCH.into(),
                node_cap::REMOTE_BUILD.into(),
                node_cap::REMOTE_ARTIFACTS_V1.into(),
            ],
            executor_backend: "strassen".into(),
            executor_sha256: "a".repeat(64),
            engine_sha256: "b".repeat(64),
            sidecar_schema_hash: Some("0x0123456789abcdef".into()),
            sidecar_sha256: Some("c".repeat(64)),
            platform: "linux/x86_64".into(),
            os_release: "Ubuntu 24.04 (6.8)".into(),
            memory_bytes: 64 << 30,
            phase: NodePhase::Ready,
            started_at_ms: 1_700_000_000_000,
            mode: "dedicated".into(),
            driver_floor: "570.0".into(),
            ssh_sessions: 2,
            models_bytes: 12 << 30,
            ..Default::default()
        };

        let frame = StatusFrame {
            node: node.clone(),
            ..Default::default()
        };
        let frame_wire = serde_json::to_value(&frame).unwrap();
        assert!(
            frame_wire.get("node").is_none(),
            "node must be flattened, not nested"
        );
        assert_eq!(frame_wire["protocol_version"], NODE_PROTOCOL_VERSION);
        assert_eq!(frame_wire["worker_id"], "w-1");
        assert_eq!(frame_wire["version"], "0.29.0");
        assert_eq!(frame_wire["phase"], "ready");
        assert_eq!(
            frame_wire["capabilities"],
            serde_json::json!(["carried_objects", "objects_batch", "remote_build", "remote_artifacts_v1"])
        );
        assert_eq!(frame_wire["executor_sha256"], "a".repeat(64));
        assert_eq!(frame_wire["sidecar_schema_hash"], "0x0123456789abcdef");
        assert_eq!(frame_wire["sidecar_sha256"], "c".repeat(64));
        assert_eq!(frame_wire["started_at_ms"], 1_700_000_000_000i64);

        let parsed_frame: StatusFrame = serde_json::from_value(frame_wire).unwrap();
        assert_eq!(parsed_frame.node, node);
        assert!(parsed_frame.node.has_capability(node_cap::CARRIED_OBJECTS));
        assert!(parsed_frame.node.has_capability(node_cap::OBJECTS_BATCH));
        assert!(parsed_frame.node.has_capability(node_cap::REMOTE_BUILD));
        assert!(parsed_frame.node.has_capability(node_cap::REMOTE_ARTIFACTS_V1));
        assert!(!parsed_frame.node.has_capability(node_cap::WEBRTC_PLAYER));

        let machine_status = MachineStatus {
            node: node.clone(),
            ..Default::default()
        };
        let status_wire = serde_json::to_value(&machine_status).unwrap();
        assert!(
            status_wire.get("node").is_none(),
            "node must be flattened, not nested"
        );
        assert_eq!(status_wire["protocol_version"], NODE_PROTOCOL_VERSION);
        assert_eq!(status_wire["version"], "0.29.0");
        assert_eq!(status_wire["phase"], "ready");
        assert_eq!(
            status_wire["capabilities"],
            serde_json::json!(["carried_objects", "objects_batch", "remote_build", "remote_artifacts_v1"])
        );
        assert_eq!(status_wire["executor_sha256"], "a".repeat(64));
        assert_eq!(status_wire["sidecar_schema_hash"], "0x0123456789abcdef");
        assert_eq!(status_wire["sidecar_sha256"], "c".repeat(64));
        assert_eq!(status_wire["started_at_ms"], 1_700_000_000_000i64);

        let parsed_status: MachineStatus = serde_json::from_value(status_wire).unwrap();
        assert_eq!(parsed_status.node, node);
    }

    #[test]
    fn canonical_node_status_fields_ignore_retired_legacy_aliases() {
        let canonical = serde_json::json!({
            "worker_id": "w-dev-pod",
            "version": "0.1.0",
            "phase": "ready",
            "executor_sha256": "e".repeat(64),
            "strassen_sha256": "d".repeat(64),
            "started_at_ms": 1_720_000_000_000i64,
            "started_at_unix_ms": 1_710_000_000_000i64
        });
        let frame: StatusFrame = serde_json::from_value(canonical).unwrap();
        assert_eq!(frame.node.executor_sha256, "e".repeat(64));
        assert_eq!(frame.node.started_at_ms, 1_720_000_000_000);

        let retired_only = serde_json::json!({
            "worker_id": "w-legacy",
            "phase": "ready",
            "strassen_sha256": "f".repeat(64),
            "started_at_unix_ms": 1_712_345_678_000i64
        });
        let frame_retired: StatusFrame = serde_json::from_value(retired_only).unwrap();
        assert!(frame_retired.node.executor_sha256.is_empty());
        assert_eq!(frame_retired.node.started_at_ms, 0);
    }

    #[test]
    fn tolerant_reader_accepts_unknown_future_fields_and_enum_variants() {
        let future_frame_json = serde_json::json!({
            "protocol_version": 99,
            "worker_id": "w-future",
            "version": "1.0.0",
            "phase": "future_phase",
            "capabilities": ["carried_objects", "future_cap"],
            "future_top_level_field": { "nested": [1, 2, 3] },
            "warm": [{
                "entrypoint": "generate",
                "level": "future_level",
                "future_warm_field": true
            }]
        });

        let frame: StatusFrame = serde_json::from_value(future_frame_json.clone()).unwrap();
        assert_eq!(frame.node.protocol_version, 99);
        assert_eq!(frame.node.phase, NodePhase::Unknown);
        assert!(!frame.node.phase.is_known());
        assert!(frame.node.has_capability("future_cap"));
        assert_eq!(frame.warm.len(), 1);
        assert_eq!(frame.warm[0].level, WarmLevel::Unknown);

        let status: MachineStatus = serde_json::from_value(future_frame_json).unwrap();
        assert_eq!(status.node.protocol_version, 99);
        assert_eq!(status.node.phase, NodePhase::Unknown);

        assert_eq!(
            serde_json::from_str::<NodePhase>(r#""future_phase""#).unwrap(),
            NodePhase::Unknown
        );
        assert_eq!(
            serde_json::from_str::<PeerTier>(r#""compute""#).unwrap(),
            PeerTier::Compute
        );
        assert_eq!(
            serde_json::from_str::<PeerTier>(r#""vault_peer""#).unwrap(),
            PeerTier::VaultPeer
        );
        assert_eq!(
            serde_json::from_str::<PeerTier>(r#""future_tier""#).unwrap(),
            PeerTier::Unknown
        );
        assert!(!PeerTier::Compute.allows_vault_sync());
        assert!(PeerTier::VaultPeer.allows_vault_sync());
        assert!(!PeerTier::Unknown.allows_vault_sync());
        assert!(!PeerTier::Unknown.is_known());
        assert_eq!(
            serde_json::from_str::<MachineKind>(r#""future_kind""#).unwrap(),
            MachineKind::Unknown
        );
        assert_eq!(
            serde_json::from_str::<Basis>(r#""future_basis""#).unwrap(),
            Basis::Unknown
        );
        assert_eq!(
            serde_json::from_str::<WarmLevel>(r#""future_level""#).unwrap(),
            WarmLevel::Unknown
        );
        assert_eq!(
            serde_json::from_str::<Status>(r#""future_status""#).unwrap(),
            Status::Unknown
        );
        assert_eq!(
            serde_json::from_str::<ItemStatus>(r#""future_item_status""#).unwrap(),
            ItemStatus::Unknown
        );
        assert_eq!(
            serde_json::from_str::<EtaBasis>(r#""future_eta_basis""#).unwrap(),
            EtaBasis::Unknown
        );
        assert_eq!(
            serde_json::from_str::<VideoSegmentStatus>(r#""future_segment_status""#).unwrap(),
            VideoSegmentStatus::Unknown
        );
    }
}
