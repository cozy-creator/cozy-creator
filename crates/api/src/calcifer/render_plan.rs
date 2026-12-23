//! GET /v1/projects/{id}/render-plan. These are predictions from one committed
//! snapshot. They are neither proof of executor support nor a charge.
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::BTreeMap;

#[derive(Debug, Serialize, Deserialize)]
pub struct RenderPlan {
    #[serde(rename = "type")]
    pub kind: String,
    pub rev: String,
    pub snapshot: String,
    pub machine: Option<String>,
    pub reported: Option<MachineReport>,
    pub targets: Vec<Target>,
    /// One entry per model reference, shared by all the named targets.
    pub downloads: BTreeMap<String, Download>,
    pub unique_missing_bytes: Option<u64>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct MachineReport {
    pub engine: String,
    pub runtime: Option<String>,
    pub backend: Option<String>,
    pub strassen_sha256: Option<String>,
    pub gpu: Option<String>,
    pub vram_bytes: Option<u64>,
    pub ram_bytes: Option<u64>,
    pub disk_free_bytes: Option<u64>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct Target {
    pub name: String,
    pub tool: String,
    pub inputs: Vec<Input>,
    pub settings: Map<String, Value>,
    /// Fields that will take their model-specific Enhanced text. Full text requires --full.
    pub enhanced_fields: Vec<String>,
    pub seed_policy: Option<String>,
    pub reuse_take: Option<u32>,
    pub package: Option<Package>,
    pub models: Vec<Model>,
    pub estimate: Estimate,
    pub changes: Vec<Change>,
    pub warnings: Vec<String>,
    pub blockers: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request: Option<Value>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Input {
    pub name: String,
    pub selection: String,
    pub take: Option<u32>,
    pub files: Option<BTreeMap<String, String>>,
    pub roles: Vec<String>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Package {
    pub name: String,
    pub release: String,
    pub source: String,
    pub executor: Option<String>,
    /// A matching backend name or binary digest is insufficient to establish semantic compatibility.
    pub executor_compatible: Option<bool>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Model {
    pub slot: String,
    pub reference: Option<String>,
    pub lane: Option<String>,
    pub components: Vec<String>,
    pub need: String,
    pub adapters: Vec<Adapter>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Adapter {
    pub reference: String,
    pub strength: Option<String>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct Download {
    pub targets: Vec<String>,
    /// Cache observations only. An executor can select a different lane or a newer compatible fix.
    pub cached: Option<Vec<crate::machine::Checkpoint>>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct Estimate {
    /// Size variables computed by the package's own estimate expressions, before a worker has run.
    pub size: Option<BTreeMap<String, f64>>,
    pub peak_ram_bytes: Option<u64>,
    pub run_ms: Option<u64>,
    pub basis: crate::machine::Basis,
    pub peak_vram_bytes: Option<u64>,
    pub peak_basis: Option<String>,
    pub cost_usd_micros: Option<u64>,
    pub cost_basis: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Change {
    pub field: String,
    pub requested: Value,
    pub effective: Value,
    pub reason: String,
}
