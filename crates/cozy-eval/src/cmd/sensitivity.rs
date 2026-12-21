//! Offline paired measurements. Only complete raw F32 captures are admissible.
//! See crates/cozy-eval/SENSITIVITY.md for the manifest and the meaning of each result.
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::Args;
use cozy_eval::{EvalError, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::ReportOutArgs;

#[derive(Debug, Args)]
pub(crate) struct SensitivityArgs {
    /// Local cozy.sensitivity/1 JSON declaring matched full little-endian .f32 tensors.
    /// Shapes, capture procedures and a runnable example are in crates/cozy-eval/SENSITIVITY.md.
    #[arg(long)]
    manifest: PathBuf,
    #[command(flatten)]
    out: ReportOutArgs,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    schema: String,
    model: String,
    recipe: String,
    captures: Vec<Sample>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
enum Split {
    Calibration,
    HeldOut,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
enum Probe {
    Operator,
    Denoiser,
    Logits,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Capture {
    input: PathBuf,
    output: PathBuf,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Sample {
    split: Split,
    probe: Probe,
    case_id: String,
    task: String,
    conditioning: String,
    seed: u64,
    step: usize,
    layer: String,
    input_shape: Vec<usize>,
    output_shape: Vec<usize>,
    #[serde(rename(serialize = "reference_capture"))]
    reference: Capture,
    #[serde(rename(serialize = "candidate_capture"))]
    candidate: Capture,
    #[serde(rename(serialize = "restored_capture"))]
    restored: Option<Capture>,
}

impl Sample {
    // Never pool across tasks, timesteps, input sizes or splits.
    fn group(
        &self,
    ) -> (
        Split,
        Probe,
        &str,
        &str,
        &str,
        u64,
        usize,
        &[usize],
        &[usize],
    ) {
        (
            self.split,
            self.probe,
            &self.case_id,
            &self.task,
            &self.conditioning,
            self.seed,
            self.step,
            &self.input_shape,
            &self.output_shape,
        )
    }
}

#[derive(Serialize)]
struct Report {
    schema: &'static str,
    model: String,
    recipe: String,
    measurements: Vec<Measurement>,
}

#[derive(Serialize)]
struct Measurement {
    #[serde(flatten)]
    sample: Sample,
    input: InputStats,
    reference_sha256: String,
    candidate: Stats,
    restored: Option<Stats>,
    reduction_fraction: Option<f64>,
}

#[derive(Serialize)]
struct InputStats {
    sha256: String,
    rms: f64,
    max_abs: f64,
    peak_row: usize,
    peak_channel: usize,
}

#[derive(Serialize)]
struct Stats {
    sha256: String,
    relative_l2: Option<f64>,
    absolute_rms: f64,
    max_abs_error: f64,
    worst_row: usize,
    max_row_rms: f64,
    p99_row_rms: f64,
    percentile_rows: usize,
    mean_kl_nats: Option<f64>,
    top1_disagreement: Option<f64>,
}

impl Stats {
    fn severity(&self) -> Option<f64> {
        self.mean_kl_nats.or(self.relative_l2)
    }

    fn restoration_metric(&self) -> f64 {
        self.mean_kl_nats.unwrap_or(self.absolute_rms)
    }
}

// Peak memory depends on the width, never on the number of tokens or frames.
struct Tensor {
    file: BufReader<File>,
    hash: Sha256,
    rows: usize,
    bytes: Vec<u8>,
    values: Vec<f64>,
}

impl Tensor {
    fn open(root: &Path, path: &Path, shape: &[usize]) -> Result<Self> {
        let resolved = root.join(path).canonicalize()?;
        if path.is_absolute()
            || !resolved.starts_with(root)
            || path.extension().is_none_or(|s| s != "f32")
            || !resolved.is_file()
        {
            return Err(EvalError::Manifest(format!(
                "expected a local .f32 capture at {}",
                path.display()
            )));
        }
        let width = shape.last().copied().unwrap_or(0);
        let count = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d));
        let Some(count) = count.filter(|n| *n > 0 && (1..=1_048_576).contains(&width)) else {
            return Err(EvalError::Manifest(format!(
                "invalid or unsupported capture shape {shape:?}"
            )));
        };
        let file = File::open(resolved)?;
        if count.checked_mul(4).map(|v| v as u64) != Some(file.metadata()?.len()) {
            return Err(EvalError::Manifest(format!(
                "{} does not contain a complete {shape:?} F32 tensor",
                path.display()
            )));
        }
        Ok(Self {
            file: BufReader::new(file),
            hash: Sha256::new(),
            rows: count / width,
            bytes: vec![0; width * 4],
            values: vec![0.; width],
        })
    }

    fn row(&mut self) -> Result<&[f64]> {
        self.file.read_exact(&mut self.bytes)?;
        self.hash.update(&self.bytes);
        for (dst, bytes) in self.values.iter_mut().zip(self.bytes.as_chunks::<4>().0) {
            let v = f32::from_le_bytes(*bytes);
            if !v.is_finite() {
                return Err(EvalError::Metric(
                    "non-finite F32 in sensitivity capture".into(),
                ));
            }
            *dst = f64::from(v);
        }
        Ok(&self.values)
    }

    fn finish(mut self) -> Result<String> {
        if self.file.read(&mut [0; 1])? != 0 {
            return Err(EvalError::Metric("capture grew during analysis".into()));
        }
        Ok(hex::encode(self.hash.finalize()))
    }

    fn input_stats(mut self) -> Result<InputStats> {
        let mut peak = (0., 0, 0);
        let mut energy = 0.;
        let count = self.rows * self.values.len();
        for i in 0..self.rows {
            for (channel, &x) in self.row()?.iter().enumerate() {
                energy += x * x;
                if x.abs() > peak.0 {
                    peak = (x.abs(), i, channel);
                }
            }
        }
        Ok(InputStats {
            sha256: self.finish()?,
            rms: (energy / count as f64).sqrt(),
            max_abs: peak.0,
            peak_row: peak.1,
            peak_channel: peak.2,
        })
    }
}

#[derive(Default)]
struct Errors {
    squared: f64,
    max_abs: f64,
    worst_row: usize,
    max_row_rms: f64,
    sampled: Vec<f64>,
    kl: f64,
    changed: usize,
}

impl Errors {
    fn add(&mut self, truth: &[f64], observed: &[f64], row: usize, rows: usize, logits: bool) {
        let mut squared = 0.;
        for (&a, &b) in truth.iter().zip(observed) {
            let e = a - b;
            self.max_abs = self.max_abs.max(e.abs());
            squared += e * e;
        }
        self.squared += squared;
        let rms = (squared / truth.len() as f64).sqrt();
        if rms > self.max_row_rms {
            self.max_row_rms = rms;
            self.worst_row = row;
        }
        // Exact tail on small tensors. Equally spaced midpoint samples on large tensors.
        let samples = rows.min(4096) as u128;
        let next = (2 * self.sampled.len() as u128 + 1) * rows as u128 / (2 * samples);
        if row as u128 == next {
            self.sampled.push(rms);
        }
        if logits {
            let (arg_a, max_a, z_a) = normalizer(truth);
            let (arg_b, max_b, z_b) = normalizer(observed);
            let mut kl = (z_b / z_a).ln();
            for (&a, &b) in truth.iter().zip(observed) {
                kl += (a - max_a).exp() / z_a * ((a - max_a) - (b - max_b));
            }
            self.kl += kl.max(0.);
            self.changed += usize::from(arg_a != arg_b);
        }
    }

    fn finish(mut self, tensor: Tensor, energy: f64, logits: bool) -> Result<Stats> {
        self.sampled.sort_unstable_by(f64::total_cmp);
        let rows = tensor.rows as f64;
        Ok(Stats {
            relative_l2: if energy > 0. {
                Some((self.squared / energy).sqrt())
            } else {
                (self.squared == 0.).then_some(0.)
            },
            absolute_rms: (self.squared / rows / tensor.values.len() as f64).sqrt(),
            max_abs_error: self.max_abs,
            worst_row: self.worst_row,
            max_row_rms: self.max_row_rms,
            p99_row_rms: self.sampled[(99 * self.sampled.len()).div_ceil(100) - 1],
            percentile_rows: self.sampled.len(),
            mean_kl_nats: logits.then_some(self.kl / rows),
            top1_disagreement: logits.then_some(self.changed as f64 / rows),
            sha256: tensor.finish()?,
        })
    }
}

fn normalizer(logits: &[f64]) -> (usize, f64, f64) {
    let mut arg = 0;
    for (i, &value) in logits.iter().enumerate() {
        if value > logits[arg] {
            arg = i;
        }
    }
    let max = logits[arg];
    (arg, max, logits.iter().map(|v| (v - max).exp()).sum())
}

fn measure(root: &Path, sample: Sample) -> Result<Measurement> {
    let inputs =
        |capture: &Capture| Tensor::open(root, &capture.input, &sample.input_shape)?.input_stats();
    let input = inputs(&sample.reference)?;
    for capture in Some(&sample.candidate)
        .into_iter()
        .chain(sample.restored.as_ref())
    {
        if capture.input != sample.reference.input && inputs(capture)?.sha256 != input.sha256 {
            return Err(EvalError::Manifest(format!(
                "{} inputs differ",
                sample.layer
            )));
        }
    }
    let outputs = |capture: &Capture| Tensor::open(root, &capture.output, &sample.output_shape);
    let mut reference = outputs(&sample.reference)?;
    let mut candidate = outputs(&sample.candidate)?;
    let mut restored = sample.restored.as_ref().map(outputs).transpose()?;
    let (mut quant, mut restore) = (Errors::default(), Errors::default());
    let mut energy = 0.;
    let logits = sample.probe == Probe::Logits;
    let rows = reference.rows;
    for row in 0..rows {
        let truth = reference.row()?;
        energy += truth.iter().map(|x| x * x).sum::<f64>();
        quant.add(truth, candidate.row()?, row, rows, logits);
        if let Some(r) = &mut restored {
            restore.add(truth, r.row()?, row, rows, logits);
        }
    }
    let candidate = quant.finish(candidate, energy, logits)?;
    let restored = restored
        .map(|t| restore.finish(t, energy, logits))
        .transpose()?;
    let reduction_fraction = restored.as_ref().and_then(|s| {
        let base = candidate.restoration_metric();
        (base > 0.).then(|| 1. - s.restoration_metric() / base)
    });
    Ok(Measurement {
        sample,
        input,
        reference_sha256: reference.finish()?,
        candidate,
        restored,
        reduction_fraction,
    })
}

impl SensitivityArgs {
    pub(crate) fn run(self) -> Result<ExitCode> {
        let path = self.manifest.canonicalize()?;
        if self.out.out_md.is_some() && self.out.out_md == self.out.out_json {
            return Err(EvalError::Config("use distinct report paths".into()));
        }
        for out in self.out.out_md.iter().chain(&self.out.out_json) {
            let resolved = if out.try_exists()? {
                out.canonicalize()?
            } else {
                out.clone()
            };
            if resolved == path || resolved.extension().is_some_and(|s| s == "f32") {
                return Err(EvalError::Config("report path overlaps an input".into()));
            }
        }
        let root = path
            .parent()
            .ok_or_else(|| EvalError::Config("missing manifest directory".into()))?;
        let manifest: Manifest = serde_json::from_reader(BufReader::new(File::open(&path)?))?;
        if manifest.schema != "cozy.sensitivity/1"
            || manifest.captures.is_empty()
            || manifest.model.trim().is_empty()
            || manifest.recipe.trim().is_empty()
        {
            return Err(EvalError::Manifest(
                "expected cozy.sensitivity/1, model, recipe and nonempty captures".into(),
            ));
        }
        let mut measurements = Vec::new();
        let mut splits = BTreeMap::new();
        let mut cases = BTreeMap::new();
        for sample in manifest.captures {
            if [
                &sample.layer,
                &sample.task,
                &sample.conditioning,
                &sample.case_id,
            ]
            .iter()
            .any(|s| s.trim().is_empty())
            {
                return Err(EvalError::Manifest(
                    "missing case_id, layer, task or conditioning".into(),
                ));
            }
            let row = measure(root, sample)?;
            let split = row.sample.split;
            if cases
                .insert(row.sample.case_id.clone(), split)
                .is_some_and(|s| s != split)
                || splits
                    .insert(row.input.sha256.clone(), split)
                    .is_some_and(|s| s != split)
            {
                return Err(EvalError::Manifest(
                    "input or case reused across calibration and held-out splits".into(),
                ));
            }
            measurements.push(row);
        }
        measurements.sort_by(|a, b| {
            a.sample
                .group()
                .cmp(&b.sample.group())
                .then(a.sample.layer.cmp(&b.sample.layer))
        });
        let mut table = String::from(
            "# Numerical sensitivity\n\nOrdered within groups by decreasing error, then by measured restoration benefit on ties. Undefined relative errors appear last.\n\n| Split | Probe | Case | Task | Conditioning | Step | Seed | Shape in → out | Layer | Relative L2 | Abs RMS | p99 row RMS | KL nats | Reduction |\n|---|---|---|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|\n",
        );
        let show = |v: Option<f64>| v.map_or_else(|| "—".to_owned(), |x| format!("{x:.5e}"));
        let cell = |s: &str| s.replace(['|', '\r', '\n'], " ");
        for group in measurements.chunk_by_mut(|a, b| a.sample.group() == b.sample.group()) {
            if group
                .windows(2)
                .any(|p| p[0].sample.layer == p[1].sample.layer)
            {
                return Err(EvalError::Manifest("duplicate sensitivity sample".into()));
            }
            group.sort_by(|a, b| {
                b.candidate
                    .severity()
                    .partial_cmp(&a.candidate.severity())
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| {
                        b.reduction_fraction
                            .partial_cmp(&a.reduction_fraction)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
            });
            for row in group {
                let s = &row.sample;
                let c = &row.candidate;
                table.push_str(&format!(
                    "| {:?} | {:?} | {} | {} | {} | {} | {} | {:?} → {:?} | {} | {} | {:.5e} | {:.5e} | {} | {} |\n",
                    s.split,
                    s.probe,
                    cell(&s.case_id),
                    cell(&s.task),
                    cell(&s.conditioning),
                    s.step,
                    s.seed,
                    s.input_shape, s.output_shape,
                    cell(&s.layer),
                    show(c.relative_l2),
                    c.absolute_rms,
                    c.p99_row_rms,
                    show(c.mean_kl_nats),
                    show(row.reduction_fraction)
                ));
            }
        }
        let report = Report {
            schema: "cozy.sensitivity-report/1",
            model: manifest.model,
            recipe: manifest.recipe,
            measurements,
        };
        self.out.write(&table, &report)?;
        print!("{table}");
        Ok(ExitCode::SUCCESS)
    }
}
