//! Extensible metric trait, registry, and built-in pure-Rust evaluation metric families.
//!
//! Every metric carries an explicit [`MetricSpec`] declaring:
//! - unique `name` and per-metric `impl_version` (preventing silent cross-version mixing),
//! - [`MetricCostClass`] (`CheapDeterministic`, `SmallModel`, `ModelBacked`),
//! - [`MetricScope`] (`PerItem`, `PairedReference`, `Population`), and
//! - `admissible_lanes` (enforcing strict separation between [`EvalLane::PairedParity`] and
//!   [`EvalLane::QualityBenchmark`] / [`EvalLane::TrainingTrajectory`]).

pub mod clip;
pub mod dinov2;
pub mod face_id;
pub mod fid;
pub mod reward;
pub mod similarity;
pub mod ssim;
pub mod video;
pub mod vlm_judge;

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use strassen_media::RgbImage;

use crate::manifest::{EvalItem, EvalLane};
use crate::{EvalError, Result};

/// Computational cost class of a registered metric, used by callers for routing/budgeting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum MetricCostClass {
    /// Pure CPU math (SSIM, MS-SSIM, PSNR, dHash, histogram, signal integrity). Milliseconds.
    CheapDeterministic,
    /// Lightweight local vision model (YuNet, ArcFace, CLIP/DINOv2).
    SmallModel,
    /// Large multimodal judge or heavy neural scorer (e.g. Qwen2.5-VL-7B via `cozy-llama`).
    ModelBacked,
}

/// Evaluation scope of a metric.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum MetricScope {
    /// Evaluates a single candidate output (no-reference signal, T2I VIEScore, CLIP-T).
    PerItem,
    /// Evaluates a `(reference, candidate)` pair (SSIM/PSNR parity, FaceID, verbatim-copy guard).
    PairedReference,
    /// Evaluates a population or trajectory of outputs (diversity, FID/KID, paired statistics).
    Population,
}

/// Self-describing metadata for one metric implementation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MetricSpec {
    /// Stable metric identifier (e.g. `"verbatim_copy"`, `"ssim_parity"`, `"face_id"`).
    pub name: String,
    /// Implementation version string (e.g. `"cozy-eval/ssim@1"`).
    pub impl_version: String,
    /// Cost class for compute routing.
    pub cost_class: MetricCostClass,
    /// Single-item, paired-reference, or population scope.
    pub scope: MetricScope,
    /// Lanes in which this metric is statistically admissible.
    pub admissible_lanes: Vec<EvalLane>,
    /// Concise human-readable description.
    pub description: String,
}

impl MetricSpec {
    /// Returns `true` if this metric is admissible under `lane`.
    pub fn is_admissible_for(&self, lane: EvalLane) -> bool {
        self.admissible_lanes.contains(&lane)
    }
}

/// Borrowed input bundle passed to [`Metric::evaluate`].
#[derive(Debug)]
pub struct MetricInput<'a> {
    pub item: &'a EvalItem,
    pub output: &'a RgbImage,
    pub reference: Option<&'a RgbImage>,
    pub lane: EvalLane,
    pub output_path: Option<&'a Path>,
    pub reference_path: Option<&'a Path>,
}

/// Structured scalar + diagnostic payload returned by [`Metric::evaluate`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetricOutput {
    pub name: String,
    pub impl_version: String,
    pub value: f64,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub details: BTreeMap<String, Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub flags: Vec<String>,
}

/// Pluggable evaluation metric trait.
///
/// External or future metrics (Strassen CLIP/SigLIP2/DINOv2, aesthetic/preference models, video
/// temporal coherence, embedding FID/KID) implement this trait and register in [`MetricRegistry`].
pub trait Metric: Send + Sync {
    /// Return this metric's static specification and lane admissibility.
    fn spec(&self) -> MetricSpec;

    /// Evaluate the metric on `input`. Return `Ok(None)` when the metric is cleanly not applicable
    /// (for example, a paired reference metric invoked on a T2I item without a reference image).
    fn evaluate(&self, input: &MetricInput<'_>) -> Result<Option<MetricOutput>>;
}

/// Registry of named [`Metric`] implementations with strict lane admissibility enforcement.
#[derive(Default)]
pub struct MetricRegistry {
    metrics: BTreeMap<String, Box<dyn Metric>>,
}

impl MetricRegistry {
    /// Create an empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a registry pre-populated with all built-in zero-weight CPU metrics:
    /// `ssim_parity`, `verbatim_copy`, `image_signal`, and `color_histogram`.
    pub fn with_builtin_cpu_metrics() -> Self {
        let mut reg = Self::new();
        reg.register(Box::new(ssim::SsimMetric::default()))
            .expect("unique built-in metric");
        reg.register(Box::new(ssim::VerbatimCopyMetric::default()))
            .expect("unique built-in metric");
        reg.register(Box::new(ssim::ImageSignalMetric))
            .expect("unique built-in metric");
        reg.register(Box::new(similarity::ColorHistogramScorer::default()))
            .expect("unique built-in metric");
        reg
    }

    /// Register a metric implementation. Refuses duplicate names so one name always maps to one
    /// `(name, impl_version)` implementation.
    pub fn register(&mut self, metric: Box<dyn Metric>) -> Result<()> {
        let spec = metric.spec();
        if spec.name.trim().is_empty() {
            return Err(EvalError::Config("metric name must not be empty".into()));
        }
        if self.metrics.contains_key(&spec.name) {
            return Err(EvalError::Config(format!(
                "duplicate metric registration for `{}`",
                spec.name
            )));
        }
        self.metrics.insert(spec.name, metric);
        Ok(())
    }

    /// Return all registered [`MetricSpec`] entries in deterministic name order.
    pub fn specs(&self) -> Vec<MetricSpec> {
        self.metrics.values().map(|m| m.spec()).collect()
    }

    /// Return the registered `(name -> impl_version)` map for report provenance stamping.
    pub fn impl_versions(&self) -> BTreeMap<String, String> {
        self.metrics
            .iter()
            .map(|(k, m)| (k.clone(), m.spec().impl_version))
            .collect()
    }

    /// Evaluate one explicitly named metric, refusing with [`EvalError::LaneViolation`] if the
    /// metric is not admissible for `input.lane`.
    pub fn evaluate_named(&self, name: &str, input: &MetricInput<'_>) -> Result<Option<MetricOutput>> {
        let metric = self
            .metrics
            .get(name)
            .ok_or_else(|| EvalError::Metric(format!("metric `{name}` is not registered")))?;
        let spec = metric.spec();
        if !spec.is_admissible_for(input.lane) {
            return Err(EvalError::LaneViolation {
                lane: input.lane,
                metric: spec.name,
                reason: format!(
                    "admissible only in {:?}, not `{}`",
                    spec.admissible_lanes, input.lane
                ),
            });
        }
        metric.evaluate(input)
    }

    /// Evaluate every registered metric admissible for `input.lane` (skipping metrics that return
    /// `Ok(None)` as non-applicable for the item).
    pub fn evaluate_all_admissible(&self, input: &MetricInput<'_>) -> Result<Vec<MetricOutput>> {
        let mut results = Vec::new();
        for metric in self.metrics.values() {
            if !metric.spec().is_admissible_for(input.lane) {
                continue;
            }
            if let Some(out) = metric.evaluate(input)? {
                results.push(out);
            }
        }
        Ok(results)
    }
}
