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
    /// Supports detached sandboxed `.wasm` workflow execution (`WORKFLOWS_V1`).
    pub const WORKFLOWS_V1: &str = "workflows_v1";
    /// Supports lease-aware zero-round-trip remote artifact retention (`POST /v1/artifacts/lease`, `DELETE /v1/artifacts/lease/{id}`).
    pub const REMOTE_ARTIFACTS_V1: &str = "remote_artifacts_v1";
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
    /// Trusted personal peer: may execute runs and sync encrypted project vaults.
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
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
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
    /// `os/arch`.
    pub platform: String,
    /// Distribution and kernel major.minor (`Ubuntu 24.04 (6.8)`); empty when unread.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub os_release: String,
    /// Host memory in bytes; 0 when unread.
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

#[derive(Default, Deserialize)]
#[serde(default)]
struct NodeStatusWire {
    protocol_version: u32,
    worker_id: String,
    version: String,
    commit: String,
    dev: bool,
    capabilities: Vec<String>,
    executor_backend: String,
    executor_sha256: String,
    strassen_sha256: String,
    engine_sha256: String,
    platform: String,
    os_release: String,
    memory_bytes: u64,
    phase: NodePhase,
    started_at_ms: Option<i64>,
    started_at_unix_ms: Option<i64>,
    mode: String,
    driver_floor: String,
    gpu_problems: Vec<String>,
    stuck: Vec<crate::machine::StuckProcess>,
    resident: Vec<crate::machine::Resident>,
    heat: Vec<crate::machine::GpuHeat>,
    ssh_sessions: u32,
    models_bytes: u64,
}

impl<'de> Deserialize<'de> for NodeStatus {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let wire = NodeStatusWire::deserialize(deserializer)?;
        let executor_sha256 = if !wire.executor_sha256.is_empty() {
            wire.executor_sha256
        } else {
            wire.strassen_sha256
        };
        let started_at_ms = wire.started_at_ms.or(wire.started_at_unix_ms).unwrap_or(0);
        Ok(Self {
            protocol_version: wire.protocol_version,
            worker_id: wire.worker_id,
            version: wire.version,
            commit: wire.commit,
            dev: wire.dev,
            capabilities: wire.capabilities,
            executor_backend: wire.executor_backend,
            executor_sha256,
            engine_sha256: wire.engine_sha256,
            platform: wire.platform,
            os_release: wire.os_release,
            memory_bytes: wire.memory_bytes,
            phase: wire.phase,
            started_at_ms,
            mode: wire.mode,
            driver_floor: wire.driver_floor,
            gpu_problems: wire.gpu_problems,
            stuck: wire.stuck,
            resident: wire.resident,
            heat: wire.heat,
            ssh_sessions: wire.ssh_sessions,
            models_bytes: wire.models_bytes,
        })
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
        assert_eq!(frame_wire["started_at_ms"], 1_700_000_000_000i64);

        let parsed_frame: StatusFrame = serde_json::from_value(frame_wire).unwrap();
        assert_eq!(parsed_frame.node, node);
        assert!(parsed_frame.node.has_capability(node_cap::CARRIED_OBJECTS));
        assert!(parsed_frame.node.has_capability(node_cap::OBJECTS_BATCH));
        assert!(parsed_frame.node.has_capability(node_cap::REMOTE_BUILD));
        assert!(parsed_frame.node.has_capability(node_cap::REMOTE_ARTIFACTS_V1));
        assert!(!parsed_frame.node.has_capability(node_cap::WEBRTC_PLAYER));
        assert_eq!(node_cap::WORKFLOWS_V1, "workflows_v1");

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
        assert_eq!(status_wire["started_at_ms"], 1_700_000_000_000i64);

        let parsed_status: MachineStatus = serde_json::from_value(status_wire).unwrap();
        assert_eq!(parsed_status.node, node);
    }

    #[test]
    fn legacy_field_aliases_deserialize_cleanly() {
        let legacy = serde_json::json!({
            "worker_id": "w-legacy",
            "version": "0.28.0",
            "phase": "ready",
            "strassen_sha256": "c".repeat(64),
            "started_at_unix_ms": 1_712_345_678_000i64,
            "runtime": "0.48.0",
            "tensorfs": "0.28.0",
            "torch": "2.15.0+cu132",
            "carried_objects": true,
            "objects_batch": true,
            "remote_build": true,
            "runtime_kernels": "legacy"
        });

        let frame: StatusFrame = serde_json::from_value(legacy.clone()).unwrap();
        assert_eq!(frame.node.worker_id, "w-legacy");
        assert_eq!(frame.node.phase, NodePhase::Ready);
        assert_eq!(frame.node.executor_sha256, "c".repeat(64));
        assert_eq!(frame.node.started_at_ms, 1_712_345_678_000);
        assert_eq!(frame.node.protocol_version, 0);

        let status: MachineStatus = serde_json::from_value(legacy).unwrap();
        assert_eq!(status.node.executor_sha256, "c".repeat(64));
        assert_eq!(status.node.started_at_ms, 1_712_345_678_000);
    }

    #[test]
    fn simultaneous_canonical_and_legacy_fields_deserialize_without_duplicate_error() {
        // Live 0.29.0-dev pods with remote_build emit both `executor_sha256` and `strassen_sha256`.
        let both = serde_json::json!({
            "worker_id": "w-dev-pod",
            "version": "0.29.0-dev",
            "phase": "ready",
            "executor_sha256": "e".repeat(64),
            "strassen_sha256": "d".repeat(64),
            "started_at_ms": 1_720_000_000_000i64,
            "started_at_unix_ms": 1_710_000_000_000i64
        });

        let frame: StatusFrame = serde_json::from_value(both.clone()).unwrap();
        assert_eq!(frame.node.executor_sha256, "e".repeat(64));
        assert_eq!(frame.node.started_at_ms, 1_720_000_000_000);

        let status: MachineStatus = serde_json::from_value(both).unwrap();
        assert_eq!(status.node.executor_sha256, "e".repeat(64));
        assert_eq!(status.node.started_at_ms, 1_720_000_000_000);

        // Empty canonical `executor_sha256` falls back to non-empty `strassen_sha256`.
        let fallback = serde_json::json!({
            "worker_id": "w-dev-pod",
            "phase": "ready",
            "executor_sha256": "",
            "strassen_sha256": "f".repeat(64)
        });
        let frame_fallback: StatusFrame = serde_json::from_value(fallback).unwrap();
        assert_eq!(frame_fallback.node.executor_sha256, "f".repeat(64));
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
