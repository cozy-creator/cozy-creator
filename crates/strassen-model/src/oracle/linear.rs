//! Explicit, single-rank diagnostic captures from one recorded linear operation.
//! Keep these activations in project-protected storage. An instrumented run changes
//! liveness and readback, so its timings cannot qualify the ordinary execution path.

use std::collections::BTreeMap;

use serde::Serialize;
use strassen::author::{AuthorError, ComputeHost, ComputeOutcome, decode_f32_slice};
use strassen::exec::{
    GraphBuilder, GraphFingerprint, NodeId, OpGraph, OpKind, TensorDesc, ValId, WeightRef,
};
use strassen::prelude::SafetensorsArchive;
use strassen::{DType, Layout};
use tensorfs::format::{ObjectRef, is_digest};

use super::{OracleReport, TapRecorder, TapSample};
use crate::{ModelError, Result};

// Bound full-tensor experiments to small sites. The ordinary executor owns its
// graph outputs. The diagnostic owns at most 4 MiB raw and decodes at most 2M
// floats. Larger experiments need pre-planned row selection.
const MAX_PAYLOAD: u64 = 4 << 20;
const MAX_HEADER: u64 = 64 << 10;

fn invalid(detail: impl ToString) -> ModelError {
    ModelError::OracleMismatch(detail.to_string())
}

/// The fixed experiment. Supply immutable content references for the resolved
/// request (prompt, media, conditioning, timestep, mask and split) and ordered
/// adapters including strengths. A site can reuse the same weight repeatedly.
#[derive(Clone, PartialEq, Eq, Serialize)]
pub struct LinearUse {
    pub model_id: String,
    pub request: ObjectRef,
    pub adapters: Vec<ObjectRef>,
    pub seed: u64,
    pub step: usize,
    pub role: String,
    pub site: String,
    /// Zero-based among linear nodes at this site in forward order.
    pub occurrence: usize,
    pub rank: usize,
    pub world_size: usize,
}

/// The resolved run under test. The reference and candidate are bound separately
/// to the caller's trusted weight and plan identities.
#[derive(Clone, Serialize)]
pub struct LinearTap {
    pub usage: LinearUse,
    pub weights: ObjectRef,
    pub lane: String,
}

#[derive(Serialize)]
struct Binding {
    tap: LinearTap,
    graph: GraphFingerprint,
    node: NodeId,
    weight: WeightRef,
    bias: Option<WeightRef>,
    ids: [ValId; 2],
    descs: [TensorDesc; 2],
}

impl LinearTap {
    fn bind(&self, graph: &OpGraph, byte_limit: u64) -> Result<Binding> {
        let u = &self.usage;
        if u.rank != 0 || u.world_size != 1 {
            return Err(invalid("cannot measure a partial rank set"));
        }
        if [&u.site, &u.role, &u.model_id, &self.lane]
            .iter()
            .any(|s| s.trim().is_empty())
            || [&u.request, &self.weights]
                .into_iter()
                .chain(&u.adapters)
                .any(|r| !is_digest(&r.sha256) || r.length == 0)
        {
            return Err(invalid("missing linear capture identity"));
        }
        let node = graph
            .nodes
            .iter()
            .filter(|node| node.name == u.site && matches!(node.op, OpKind::Linear { .. }))
            .nth(u.occurrence)
            .ok_or_else(|| invalid("requested linear site/occurrence is not materialized"))?;
        let (OpKind::Linear { weight, bias, .. }, [input], [output]) =
            (&node.op, node.inputs.as_slice(), node.outputs.as_slice())
        else {
            return Err(invalid("linear capture requires one input and one output"));
        };
        let desc = |id| {
            graph
                .value_desc(id)
                .cloned()
                .ok_or_else(|| invalid("missing value"))
        };
        let descs = [desc(*input)?, desc(*output)?];
        let mut remaining = byte_limit.min(MAX_PAYLOAD);
        for d in &descs {
            let bytes = d.byte_len().map_err(invalid)?;
            if d.layout != Layout::Contiguous
                || bytes == 0
                || !matches!(d.dtype, DType::F32 | DType::Bf16 | DType::Fp16)
            {
                return Err(invalid(
                    "capture needs nonempty contiguous F32, BF16 or F16 tensors",
                ));
            }
            remaining = remaining
                .checked_sub(bytes)
                .ok_or_else(|| invalid("linear tap exceeds payload budget"))?;
        }
        let fingerprint = graph.compute_fingerprint();
        if fingerprint != graph.fingerprint {
            return Err(invalid("stale graph fingerprint"));
        }
        Ok(Binding {
            tap: self.clone(),
            graph: fingerprint,
            node: node.id,
            weight: weight.clone(),
            bias: bias.clone(),
            ids: [*input, *output],
            descs,
        })
    }
}

/// Raw native activations, limited to one fully observed use. Never printed by Debug.
pub struct LinearCapture {
    binding: Binding,
    data: [Vec<u8>; 2],
    report: OracleReport,
}

fn run(
    host: &mut impl ComputeHost,
    graph: &OpGraph,
    inputs: &BTreeMap<ValId, Vec<u8>>,
) -> Result<ComputeOutcome> {
    let outcome = host.run_graph(graph, inputs).map_err(|e| match e {
        AuthorError::Cancelled => ModelError::Cancelled,
        e => ModelError::Execution(e.to_string()),
    })?;
    if outcome.graph_fingerprint != graph.fingerprint {
        return Err(invalid("host returned a different graph"));
    }

    Ok(outcome)
}

impl TapRecorder {
    /// Run an existing forward exactly once under the normal host. The input and
    /// output must be materialized. Extend their lifetimes before planning. The
    /// caller grants a diagnostic payload limit separate from device admission.
    pub fn capture_linear(
        host: &mut impl ComputeHost,
        graph: &OpGraph,
        inputs: &BTreeMap<ValId, Vec<u8>>,
        tap: &LinearTap,
        byte_limit: u64,
    ) -> Result<(ComputeOutcome, LinearCapture)> {
        let binding = tap.bind(graph, byte_limit)?;
        let mut observed = graph.clone();
        for id in binding.ids {
            if !observed.outputs.contains(&id) {
                observed.outputs.push(id);
            }
        }
        observed.fingerprint = observed.compute_fingerprint();
        let mut outcome = run(host, &observed, inputs)?;
        let mut take = |id| {
            let outputs = &mut outcome.exec.outputs;
            if graph.outputs.contains(&id) {
                outputs.get(&id).cloned()
            } else {
                outputs.remove(&id)
            }
            .ok_or_else(|| invalid("missing observed value"))
        };
        let data = [take(binding.ids[0])?, take(binding.ids[1])?];
        Ok((outcome, LinearCapture::new(binding, data)?))
    }
}

/// Full output error at a fixed input. An undefined relative norm is distinct from zero.
#[derive(Debug, PartialEq)]
pub struct LinearError {
    pub elements: usize,
    pub absolute_l2: f64,
    pub relative_l2: Option<f64>,
    pub p99_abs: f64,
    pub max_abs: f64,
}

const ROLES: [&str; 2] = ["input", "output"];

impl LinearCapture {
    fn new(binding: Binding, data: [Vec<u8>; 2]) -> Result<Self> {
        let mut recorder = TapRecorder::enabled();
        let tap = &binding.tap;
        let u = &tap.usage;
        for ((role, desc), bytes) in ROLES.into_iter().zip(&binding.descs).zip(&data) {
            if bytes.len() as u64 != desc.byte_len().map_err(invalid)? {
                return Err(invalid("truncated linear capture"));
            }
            let values = decode_f32_slice(bytes, desc.dtype).map_err(invalid)?;
            let sample = TapSample::from_f32_slice(
                format!("{}#{}.{}.{}", u.site, u.occurrence, u.role, role),
                Some(u.step),
                desc.shape.clone(),
                desc.dtype.to_string(),
                &values,
            );
            if sample.non_finite_count != 0 {
                return Err(invalid(format!("nonfinite {role} activation")));
            }
            recorder.record(sample, None);
        }
        let report = recorder.to_report(&u.model_id, &tap.lane, u.seed);
        Ok(Self {
            binding,
            data,
            report,
        })
    }

    pub fn report(&self) -> &OracleReport {
        &self.report
    }

    pub fn tap(&self) -> &LinearTap {
        &self.binding.tap
    }

    /// Slot and key, to group repeated uses within one resolved checkpoint.
    pub fn weight(&self) -> &WeightRef {
        &self.binding.weight
    }

    /// Preserve exact native input bytes for replay on a different lane.
    pub fn input(&self) -> (&TensorDesc, &[u8]) {
        (&self.binding.descs[0], &self.data[0])
    }

    /// Full error for the same use and input under two explicitly selected runs.
    /// This does not infer which kernel or lane ran from the numerical result.
    pub fn compare(&self, other: &Self) -> Result<LinearError> {
        self.require_same_use(&other.binding)?;
        if self.input() != other.input() {
            return Err(invalid("mismatched activation inputs"));
        }
        self.compare_output(&other.data[1])
    }

    /// Execute the selected candidate's recorded operator and precision contract
    /// through its own host on this exact input. No preceding layers run. The
    /// isolated graph can use a different residency or fusion strategy, so this
    /// diagnostic cannot establish whole-model kernel selection or performance.
    pub fn replay(
        &self,
        host: &mut impl ComputeHost,
        candidate: &OpGraph,
        tap: &LinearTap,
        byte_limit: u64,
    ) -> Result<LinearError> {
        let binding = tap.bind(candidate, byte_limit)?;
        self.require_same_use(&binding)?;
        let node = candidate
            .node(binding.node)
            .ok_or_else(|| invalid("missing linear"))?;
        if !node.state_in.is_empty() || !node.state_out.is_empty() {
            return Err(invalid("cannot isolate a stateful operation"));
        }
        let mut graph = GraphBuilder::new();
        let input = graph.input("activation", binding.descs[0].clone());
        let output = graph.push_op(
            &node.name,
            node.op.clone(),
            vec![input],
            vec![("result".into(), binding.descs[1].clone())],
            node.precision,
            &[],
            &[],
        )[0];
        graph.mark_output(output);
        let graph = graph.finish().map_err(invalid)?;
        let values = BTreeMap::from([(input, self.data[0].clone())]);
        let out = run(host, &graph, &values)?;
        self.compare_output(
            out.exec
                .outputs
                .get(&output)
                .ok_or_else(|| invalid("missing replay output"))?,
        )
    }

    fn require_same_use(&self, b: &Binding) -> Result<()> {
        let a = &self.binding;
        let same_key = |x: &WeightRef, y: &WeightRef| x.slot == y.slot && x.key == y.key;
        if a.tap.usage != b.tap.usage
            || a.descs != b.descs
            || !same_key(&a.weight, &b.weight)
            || !match (&a.bias, &b.bias) {
                (Some(x), Some(y)) => same_key(x, y),
                (None, None) => true,
                _ => false,
            }
        {
            return Err(invalid(
                "linear measurements require the same use, geometry and exact input",
            ));
        }
        Ok(())
    }

    fn compare_output(&self, output: &[u8]) -> Result<LinearError> {
        if output.len() != self.data[1].len() {
            return Err(invalid("replay output length mismatch"));
        }
        let dtype = self.binding.descs[1].dtype;
        let reference = decode_f32_slice(&self.data[1], dtype).map_err(invalid)?;
        let candidate = decode_f32_slice(output, dtype).map_err(invalid)?;
        if candidate.iter().any(|v| !v.is_finite()) {
            return Err(invalid("nonfinite replay output"));
        }
        let mut differences = Vec::with_capacity(reference.len());
        let (mut energy, mut residual, mut max_abs) = (0.0, 0.0, 0.0_f64);
        for (x, y) in reference.into_iter().zip(candidate) {
            let x = f64::from(x);
            let diff = (x - f64::from(y)).abs();
            energy += x * x;
            residual += diff * diff;
            max_abs = max_abs.max(diff);
            differences.push(diff);
        }
        let elements = differences.len();
        let p99 = (elements * 99).div_ceil(100) - 1;
        let p99_abs = *differences.select_nth_unstable_by(p99, f64::total_cmp).1;
        let absolute_l2 = residual.sqrt();
        let relative_l2 = if residual == 0.0 {
            Some(0.0)
        } else if energy > 0.0 {
            Some(absolute_l2 / energy.sqrt())
        } else {
            None
        };
        Ok(LinearError {
            elements,
            absolute_l2,
            relative_l2,
            p99_abs,
            max_abs,
        })
    }

    /// Caller owns retention. No automatic filesystem or network write.
    pub fn to_safetensors(&self) -> Result<Vec<u8>> {
        let mut header = serde_json::Map::new();
        header.insert(
            "__metadata__".to_owned(),
            serde_json::json!({
                "cozy.linear": serde_json::to_string(&self.binding).map_err(invalid)?
            }),
        );
        let mut start = 0;
        for ((name, desc), data) in ROLES.into_iter().zip(&self.binding.descs).zip(&self.data) {
            let end = start + data.len();
            let dtype = match desc.dtype {
                DType::F32 => "F32",
                DType::Fp16 => "F16",
                DType::Bf16 => "BF16",
                _ => return Err(invalid("unexpected capture dtype")),
            };
            header.insert(
                name.into(),
                serde_json::json!({
                    "dtype":dtype, "shape":desc.shape, "data_offsets":[start, end]
                }),
            );
            start = end;
        }
        let header = serde_json::to_vec(&header).map_err(invalid)?;
        let len = header.len().next_multiple_of(8);
        if len as u64 > MAX_HEADER {
            return Err(invalid("capture metadata too large"));
        }
        let mut bytes = Vec::with_capacity(8 + len + start);
        bytes.extend_from_slice(&(len as u64).to_le_bytes());
        bytes.extend_from_slice(&header);
        bytes.resize(8 + len, b' ');
        for data in &self.data {
            bytes.extend_from_slice(data);
        }
        Ok(bytes)
    }

    /// Re-bind to the expected forward and trusted capture receipt. Never infer a
    /// missing sample from a sketch, or accept the artifact's identity on faith.
    pub fn from_safetensors(
        graph: &OpGraph,
        tap: &LinearTap,
        expected: &ObjectRef,
        bytes: &[u8],
    ) -> Result<Self> {
        let binding = tap.bind(graph, MAX_PAYLOAD)?;
        if bytes.len() as u64 > MAX_PAYLOAD + MAX_HEADER + 8 || &ObjectRef::of(bytes) != expected {
            return Err(invalid("capture receipt mismatch"));
        }
        let archive = SafetensorsArchive::from_bytes_with_max_header(bytes, MAX_HEADER)?;
        let identity = serde_json::to_string(&binding).map_err(invalid)?;
        if archive.len() != 2 || archive.metadata_str("cozy.linear") != Some(&identity) {
            return Err(invalid("stale or incomplete linear capture"));
        }
        let read = |idx: usize| {
            let value = archive.tensor(ROLES[idx])?;
            let desc = &binding.descs[idx];
            if value.dtype != desc.dtype || value.shape != desc.shape {
                return Err(invalid("invalid capture dtype or shape"));
            }
            Ok(value.as_bytes().to_vec())
        };
        let data = [read(0)?, read(1)?];
        Self::new(binding, data)
    }
}

#[cfg(test)]
mod tests;
