//! Offline minimax screening over measured encodings. Payload is additive for
//! independent encoded tensors. Latency, deduplication, VRAM and quality aren't.
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::BufReader;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::Args;
use cozy_eval::{EvalError, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Args)]
pub(crate) struct PrecisionPlanArgs {
    /// JSON output of tfs measure. Repeat for alternative encodings on the same source.
    #[arg(long, required = true)]
    report: Vec<PathBuf>,
    /// Logical payload budget for the union of measured keys, including protected source tensors.
    #[arg(long)]
    max_payload_bytes: u64,
    /// Retain an exact source tensor by component:key. Repeatable.
    #[arg(long)]
    keep: Vec<String>,
}

#[derive(Deserialize)]
struct Report {
    schema: String,
    mode: String,
    source_header: String,
    implementation: String,
    identity: String,
    scheme: String,
    selected_keys: usize,
    encoded_payload_bytes: u64,
    source_bytes_read: u64,
    selected: Vec<Selected>,
    measurements: Vec<Measurement>,
}

#[derive(Deserialize)]
struct Selected {
    spec: Spec,
    encoded_payload_bytes: u64,
}

#[derive(Deserialize)]
struct Spec {
    component: String,
    key: String,
    shape: [u64; 2],
    source_dtype: String,
    encoding: Encoding,
    strategy: String,
}

#[derive(Deserialize)]
struct Encoding {
    scheme: String,
}

#[derive(Deserialize)]
struct Measurement {
    component: String,
    key: String,
    source_bytes_read: u64,
    relative_frobenius: f64,
    sse: f64,
    energy: f64,
}

#[derive(Serialize)]
struct Choice {
    scheme: String,
    payload_bytes: u64,
    relative_frobenius: f64,
    evidence_id: Option<String>,
}

struct Alternatives {
    shape: [u64; 2],
    dtype: String,
    energy: f64,
    candidates: Vec<Choice>,
}

type Key = (String, String);
type Measurements = BTreeMap<Key, Alternatives>;

fn invalid(reason: &str) -> EvalError {
    EvalError::Config(format!("precision evidence: {reason}"))
}

fn digest(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn add(total: u64, amount: u64) -> Result<u64> {
    total
        .checked_add(amount)
        .ok_or_else(|| invalid("payload size overflow"))
}

fn collect(report: Report, inputs: &mut Measurements) -> Result<()> {
    if report.schema != "tensorfs.quantization-preview/1"
        || report.mode != "measure"
        || !digest(&report.identity)
        || report.selected_keys == 0
        || report.selected.len() != report.selected_keys
        || report.measurements.len() != report.selected_keys
    {
        return Err(invalid("complete tfs measure reports are required"));
    }
    let mut rows = BTreeMap::new();
    for m in report.measurements {
        if rows
            .insert((m.component.clone(), m.key.clone()), m)
            .is_some()
        {
            return Err(invalid("duplicate measurement"));
        }
    }

    let mut source_bytes = 0;
    let mut payload_bytes = 0;
    for selected in report.selected {
        let spec = selected.spec;
        let size = selected.encoded_payload_bytes;
        if spec.component.is_empty()
            || spec.key.is_empty()
            || size == 0
            || spec.strategy.is_empty()
            || report.scheme.is_empty()
            || report.scheme == "source"
            || report.scheme != spec.encoding.scheme
        {
            return Err(invalid("invalid selection or mismatched scheme"));
        }
        let key = (spec.component, spec.key);
        let m = rows
            .remove(&key)
            .ok_or_else(|| invalid("missing tensor measurement"))?;
        let width = match spec.source_dtype.as_str() {
            "F32" => 4,
            "F16" | "BF16" => 2,
            _ => return Err(invalid("unsupported source dtype")),
        };
        let bytes = spec.shape[0]
            .checked_mul(spec.shape[1])
            .and_then(|n| n.checked_mul(width))
            .ok_or_else(|| invalid("shape overflow"))?;
        // The global-scale pass for streamed NVFP4 can read the matrix twice.
        // Only the original shape contributes to the cost of keeping it exact.
        let second_pass =
            report.scheme == "nvfp4" && bytes.checked_mul(2) == Some(m.source_bytes_read);
        if bytes == 0 || (bytes != m.source_bytes_read && !second_pass) {
            return Err(invalid("source byte count does not match shape"));
        }
        source_bytes = add(source_bytes, m.source_bytes_read)?;
        payload_bytes = add(payload_bytes, size)?;
        let error = m.relative_frobenius;
        if [m.energy, m.sse, error]
            .iter()
            .any(|v| !v.is_finite() || *v < 0.0)
            || (m.energy == 0.0 && (m.sse != 0.0 || error != 0.0))
            || (m.energy > 0.0
                && ((m.sse / m.energy).sqrt() - error).abs() > 1e-10 * error.max(1.0))
        {
            return Err(invalid("inconsistent tensor error"));
        }

        let entry = inputs.entry(key).or_insert_with(|| Alternatives {
            shape: spec.shape,
            dtype: spec.source_dtype.clone(),
            energy: m.energy,
            candidates: vec![Choice {
                scheme: "source".into(),
                payload_bytes: bytes,
                relative_frobenius: 0.0,
                evidence_id: None,
            }],
        });
        if entry.shape != spec.shape
            || entry.dtype != spec.source_dtype
            || (entry.energy - m.energy).abs() > 1e-9 * m.energy.max(entry.energy)
            || entry.candidates.iter().any(|c| c.scheme == report.scheme)
        {
            return Err(invalid(
                "different tensor metadata or duplicate scheme for a key",
            ));
        }
        entry.candidates.push(Choice {
            scheme: report.scheme.clone(),
            payload_bytes: size,
            relative_frobenius: error,
            evidence_id: Some(report.identity.clone()),
        });
    }
    if report.source_bytes_read != source_bytes || report.encoded_payload_bytes != payload_bytes {
        return Err(invalid("report totals disagree with tensor measurements"));
    }
    Ok(())
}

#[derive(Serialize)]
struct Pick<'a> {
    component: &'a str,
    key: &'a str,
    protected: bool,
    #[serde(flatten)]
    choice: &'a Choice,
}

fn plan(
    inputs: &mut Measurements,
    ceiling: u64,
    keep: &BTreeSet<Key>,
) -> Result<serde_json::Value> {
    if keep.iter().any(|k| !inputs.contains_key(k)) {
        return Err(invalid("protected key was never measured"));
    }
    let mut levels = vec![0.0];
    let mut original = 0;
    for (key, entry) in inputs.iter_mut() {
        original = add(original, entry.candidates[0].payload_bytes)?;
        if keep.contains(key) {
            entry.candidates.truncate(1);
        }
        entry.candidates.sort_by(|a, b| {
            a.payload_bytes
                .cmp(&b.payload_bytes)
                .then_with(|| a.relative_frobenius.total_cmp(&b.relative_frobenius))
                .then_with(|| a.scheme.cmp(&b.scheme))
        });
        levels.extend(entry.candidates.iter().map(|c| c.relative_frobenius));
    }
    levels.sort_by(f64::total_cmp);
    levels.dedup();

    // At a fixed error cap, choosing the cheapest eligible candidate per key
    // gives the smallest possible total. Feasibility is monotone in the cap.
    let index = levels.partition_point(|&cap| {
        inputs
            .values()
            .try_fold(0_u64, |total, entry| {
                let c = entry
                    .candidates
                    .iter()
                    .find(|c| c.relative_frobenius <= cap)?;
                total.checked_add(c.payload_bytes)
            })
            .is_none_or(|sum| sum > ceiling)
    });
    let cap = *levels
        .get(index)
        .ok_or_else(|| invalid("payload budget is infeasible"))?;
    let mut choices = Vec::with_capacity(inputs.len());
    let mut total = 0;
    for (key, entry) in inputs.iter() {
        let choice = entry
            .candidates
            .iter()
            .find(|c| c.relative_frobenius <= cap)
            .ok_or_else(|| invalid("no eligible encoding"))?;
        total = add(total, choice.payload_bytes)?;
        choices.push(Pick {
            component: &key.0,
            key: &key.1,
            protected: keep.contains(key),
            choice,
        });
    }
    Ok(serde_json::json!({
        "schema":"cozy-eval.precision-plan/1", "production_qualified":false,
        "scope":"union of measured tensors only, excluding unmeasured keys and container overhead",
        "objective":"minimize worst measured relative weight error, then payload bytes",
        "max_payload_bytes":ceiling, "source_payload_bytes":original,
        "selected_payload_bytes":total, "worst_relative_frobenius":cap, "choices":choices
    }))
}

impl PrecisionPlanArgs {
    pub(crate) fn run(self) -> Result<ExitCode> {
        let keep = self
            .keep
            .iter()
            .map(|s| {
                s.split_once(':')
                    .map(|(c, k)| (c.to_owned(), k.to_owned()))
                    .ok_or_else(|| invalid("--keep expects component:key"))
            })
            .collect::<Result<BTreeSet<_>>>()?;
        let mut inputs = Measurements::new();
        let mut source = None;
        for path in self.report {
            let r: Report = serde_json::from_reader(BufReader::new(File::open(path)?))?;
            let stamp = (r.source_header.clone(), r.implementation.clone());
            if !r.source_header.strip_prefix("sha256:").is_some_and(digest)
                || !digest(&r.implementation)
                || source.as_ref().is_some_and(|prev| prev != &stamp)
            {
                return Err(invalid("source header or converter identity differs"));
            }
            source = Some(stamp);
            collect(r, &mut inputs)?;
        }
        let (header, implementation) = source.ok_or_else(|| invalid("missing reports"))?;
        let mut result = plan(&mut inputs, self.max_payload_bytes, &keep)?;
        result["source_header"] = header.into();
        result["implementation"] = implementation.into();
        println!("{}", serde_json::to_string_pretty(&result)?);
        Ok(ExitCode::SUCCESS)
    }
}
