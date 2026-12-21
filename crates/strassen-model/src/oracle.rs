//! Pre-rewrite parity oracle: `TapSample`, `TapRecorder`, `OracleReport`, and
//! `compare_against_oracle` (`cr-420`).
//!
//! Zero-overhead fast path when recording is disabled (single atomic load, CUDA-Graph safe).
//! Catches BOTH directional regressions (flipped CFG sign, wrong mask -> low cosine) AND
//! magnitude/scale regressions (dropped quant scale -> low PSNR / L2 norm drift).

#![forbid(unsafe_code)]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use serde::{Deserialize, Serialize};
use strassen::{StepCtx, Tensor};
use thiserror::Error;

use crate::error::Result;

/// Maximum evenly-strided float samples retained in each [`TapSample::sketch`] for cosine/PSNR.
pub const DEFAULT_TAP_SKETCH_LEN: usize = 256;

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn checksum_f32_slice(values: &[f32]) -> u64 {
    let mut h = FNV_OFFSET;
    for &v in values {
        // Canonicalize -0.0 to +0.0 for deterministic hashing.
        let bits = if v == 0.0 { 0u32 } else { v.to_bits() };
        for b in bits.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(FNV_PRIME);
        }
    }
    h
}

fn build_sketch(values: &[f32], max_len: usize) -> Vec<f32> {
    if values.len() <= max_len {
        return values.to_vec();
    }
    let cap = max_len.max(1);
    let mut out = Vec::with_capacity(cap);
    let last = values.len() - 1;
    for i in 0..cap {
        let idx = (i * last) / (cap - 1).max(1);
        out.push(values[idx]);
    }
    out
}

/// Captured statistical and sketch summary for one intermediate activation or latent tap.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TapSample {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<usize>,
    pub shape: Vec<usize>,
    pub dtype: String,
    pub numel: usize,
    pub mean: f64,
    pub std: f64,
    pub l2_norm: f64,
    pub min: f64,
    pub max: f64,
    pub non_finite_count: usize,
    pub checksum: u64,
    pub sketch: Vec<f32>,
}

impl TapSample {
    fn valid_summary(&self) -> bool {
        self.shape
            .iter()
            .try_fold(1_usize, |size, &dim| size.checked_mul(dim))
            .is_some_and(|size| self.numel == size)
            && self.sketch.len() == self.numel.min(DEFAULT_TAP_SKETCH_LEN)
            && self.sketch.iter().all(|v| v.is_finite())
            && [self.mean, self.std, self.min, self.max, self.l2_norm]
                .iter()
                .all(|v| v.is_finite())
            && self.l2_norm >= 0.0
            && self.std >= 0.0
            && self.min <= self.max
            && !self.dtype.trim().is_empty()
    }

    /// Summarize a host `f32` tensor slice into a [`TapSample`].
    pub fn from_f32_slice(
        name: impl Into<String>,
        step: Option<usize>,
        shape: Vec<usize>,
        dtype: impl Into<String>,
        values: &[f32],
    ) -> Self {
        let numel = values.len();
        let mut sum = 0.0_f64;
        let mut sum_sq = 0.0_f64;
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        let mut non_finite_count = 0usize;
        let mut finite_count = 0usize;

        for &v in values {
            let vf = f64::from(v);
            if vf.is_finite() {
                sum += vf;
                sum_sq += vf * vf;
                min_v = min_v.min(vf);
                max_v = max_v.max(vf);
                finite_count += 1;
            } else {
                non_finite_count += 1;
            }
        }

        let mean = if finite_count > 0 {
            sum / (finite_count as f64)
        } else {
            0.0
        };
        let var = if finite_count > 0 {
            (sum_sq / (finite_count as f64) - mean * mean).max(0.0)
        } else {
            0.0
        };
        let l2_norm = sum_sq.sqrt();
        if finite_count == 0 {
            min_v = 0.0;
            max_v = 0.0;
        }

        Self {
            name: name.into(),
            step,
            shape,
            dtype: dtype.into(),
            numel,
            mean,
            std: var.sqrt(),
            l2_norm,
            min: min_v,
            max: max_v,
            non_finite_count,
            checksum: checksum_f32_slice(values),
            sketch: build_sketch(values, DEFAULT_TAP_SKETCH_LEN),
        }
    }

    /// Download `tensor` via `ctx` and record a [`TapSample`].
    pub fn from_tensor(
        name: impl Into<String>,
        step: Option<usize>,
        ctx: &StepCtx,
        tensor: &Tensor,
    ) -> Result<Self> {
        let host = ctx.to_host_f32(tensor)?;
        Ok(Self::from_f32_slice(
            name,
            step,
            tensor.shape().to_vec(),
            tensor.dtype().to_string(),
            &host,
        ))
    }
}

/// Zero-overhead runtime tap recorder attached to [`crate::RunCtx`].
#[derive(Debug, Clone)]
pub struct TapRecorder {
    enabled: Arc<AtomicBool>,
    samples: Vec<TapSample>,
    output_digest: Option<String>,
    decoded_rgb: Option<Vec<u8>>,
    width: Option<u32>,
    height: Option<u32>,
    frames: Option<u32>,
    steps: Option<u32>,
}

impl Default for TapRecorder {
    fn default() -> Self {
        Self::disabled()
    }
}

impl TapRecorder {
    /// Construct a disabled tap recorder (0 ns single atomic check on `is_enabled()`).
    pub fn disabled() -> Self {
        Self::new(false)
    }

    /// Construct an enabled tap recorder ready to capture pre-rewrite or candidate oracle taps.
    pub fn enabled() -> Self {
        Self::new(true)
    }

    pub fn new(enabled: bool) -> Self {
        Self {
            enabled: Arc::new(AtomicBool::new(enabled)),
            samples: Vec::new(),
            output_digest: None,
            decoded_rgb: None,
            width: None,
            height: None,
            frames: None,
            steps: None,
        }
    }

    /// Single atomic load fast path (CUDA-Graph safe when disabled).
    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Acquire)
    }

    /// Toggle recording on or off.
    pub fn set_enabled(&self, enabled: bool) {
        self.enabled.store(enabled, Ordering::Release);
    }

    /// Record one [`TapSample`] if recording is enabled.
    pub fn record(&mut self, mut sample: TapSample, override_name: Option<&str>) {
        if !self.is_enabled() {
            return;
        }
        if let Some(name) = override_name
            && sample.name.is_empty()
        {
            sample.name = name.to_owned();
        }
        self.samples.push(sample);
    }

    /// Record an `f32` slice directly when enabled.
    pub fn record_f32(
        &mut self,
        name: impl Into<String>,
        step: Option<usize>,
        shape: Vec<usize>,
        values: &[f32],
    ) {
        if !self.is_enabled() {
            return;
        }
        self.samples
            .push(TapSample::from_f32_slice(name, step, shape, "F32", values));
    }

    /// Attach a canonical output digest (e.g., SHA-256 hex of encoded PNG/MP4).
    pub fn set_output_digest(&mut self, digest: impl Into<String>) {
        self.output_digest = Some(digest.into());
    }

    /// Attach decoded RGB8 pixels (or deterministic sample) for decode PSNR verification.
    pub fn set_decoded_rgb(&mut self, rgb: Vec<u8>) {
        self.decoded_rgb = Some(rgb);
    }

    /// Attach output spatial dimensions `(width, height)` for oracle identity verification.
    pub fn set_dimensions(&mut self, width: u32, height: u32) {
        self.width = Some(width);
        self.height = Some(height);
    }

    /// Attach video frame count for oracle identity verification.
    pub fn set_frames(&mut self, frames: u32) {
        self.frames = Some(frames);
    }

    /// Attach denoising step count for oracle identity verification.
    pub fn set_steps(&mut self, steps: u32) {
        self.steps = Some(steps);
    }

    pub fn samples(&self) -> &[TapSample] {
        &self.samples
    }

    /// Finalize captured taps into a serializable [`OracleReport`].
    pub fn to_report(
        &self,
        model_id: impl Into<String>,
        lane: impl Into<String>,
        seed: u64,
    ) -> OracleReport {
        OracleReport {
            model_id: model_id.into(),
            lane: lane.into(),
            seed,
            width: self.width,
            height: self.height,
            frames: self.frames,
            steps: self.steps,
            taps: self.samples.clone(),
            output_digest: self.output_digest.clone(),
            decoded_rgb: self.decoded_rgb.clone(),
        }
    }
}

/// Serializable pre-rewrite or candidate parity oracle snapshot (`cr-420`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OracleReport {
    pub model_id: String,
    pub lane: String,
    pub seed: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frames: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steps: Option<u32>,
    pub taps: Vec<TapSample>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_digest: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decoded_rgb: Option<Vec<u8>>,
}

impl OracleReport {
    /// Attach output spatial dimensions `(width, height)` to this report.
    pub fn with_dimensions(mut self, width: u32, height: u32) -> Self {
        self.width = Some(width);
        self.height = Some(height);
        self
    }

    /// Attach video frame count to this report.
    pub fn with_frames(mut self, frames: u32) -> Self {
        self.frames = Some(frames);
        self
    }

    /// Attach denoising step count to this report.
    pub fn with_steps(mut self, steps: u32) -> Self {
        self.steps = Some(steps);
        self
    }

    pub fn to_json_pretty(&self) -> std::result::Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    pub fn from_json(json: &str) -> std::result::Result<Self, serde_json::Error> {
        serde_json::from_str(json)
    }
}

/// Per-tap comparison metrics produced by [`compare_against_oracle`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TapDelta {
    pub name: String,
    pub cosine: f64,
    pub psnr_db: f64,
    pub l2_norm_ratio: f64,
    pub max_abs_diff: f64,
}

/// Aggregate parity comparison result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OracleComparison {
    pub passed: bool,
    pub min_observed_cosine: f64,
    pub min_observed_psnr_db: f64,
    pub decode_psnr_db: Option<f64>,
    pub deltas: Vec<TapDelta>,
    pub failures: Vec<String>,
}

/// Error returned when a candidate fails [`compare_against_oracle`].
#[derive(Debug, Clone, Error)]
#[error("oracle parity check failed ({} failure(s)): {}", comparison.failures.len(), comparison.failures.join("; "))]
pub struct OracleMismatchError {
    pub comparison: OracleComparison,
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 && nb == 0.0 {
        return 1.0;
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    (dot / (na.sqrt() * nb.sqrt())).clamp(-1.0, 1.0)
}

fn psnr_f32(oracle: &[f32], candidate: &[f32]) -> (f64, f64) {
    if oracle.is_empty() {
        return (f64::INFINITY, 0.0);
    }
    let mut mse = 0.0_f64;
    let mut peak = 0.0_f64;
    let mut max_abs = 0.0_f64;
    for (&o, &c) in oracle.iter().zip(candidate.iter()) {
        let of = f64::from(o);
        let cf = f64::from(c);
        let diff = (of - cf).abs();
        max_abs = max_abs.max(diff);
        mse += diff * diff;
        peak = peak.max(of.abs());
    }
    mse /= oracle.len() as f64;
    if mse == 0.0 {
        return (f64::INFINITY, 0.0);
    }
    let ref_peak = peak.max(1.0);
    let psnr = 20.0 * (ref_peak / mse.sqrt()).log10();
    (psnr, max_abs)
}

fn psnr_u8(oracle: &[u8], candidate: &[u8]) -> f64 {
    if oracle.is_empty() {
        return f64::INFINITY;
    }
    let mut mse = 0.0_f64;
    for (&o, &c) in oracle.iter().zip(candidate.iter()) {
        let d = f64::from(o) - f64::from(c);
        mse += d * d;
    }
    mse /= oracle.len() as f64;
    if mse == 0.0 {
        return f64::INFINITY;
    }
    20.0 * (255.0 / mse.sqrt()).log10()
}

/// Compare `candidate` against a pre-rewrite `oracle` report (`cr-420`).
///
/// Fails closed whenever:
/// - `min_cosine` or `min_psnr` is non-finite;
/// - report identity metadata (`model_id`, `lane`, `seed`, `width`, `height`, `frames`, `steps`)
///   is missing (`model_id`/`lane`) or diverges between `oracle` and `candidate`;
/// - `oracle.taps` or `candidate.taps` is empty (0 comparisons NEVER pass);
/// - tap count, tap names, step indices, shapes, element counts, or sketch lengths diverge, or
///   any tap has 0 elements;
/// - any tap has an invalid summary, a truncated sketch, a mismatched dtype, or NaN/Inf;
/// - exactly one of a pair has zero energy in the observed values, even outside the sketch;
/// - any tap's cosine similarity drops below `min_cosine` (e.g., flipped CFG sign / wrong mask);
/// - any tap's PSNR drops below `min_psnr` (e.g., dropped quantization scale where cosine alone
///   would remain 1.0!);
/// - decoded RGB buffer is empty, missing on candidate, length-mismatched, or drops below
///   `min_psnr`.
pub fn compare_against_oracle(
    oracle: &OracleReport,
    candidate: &OracleReport,
    min_cosine: f64,
    min_psnr: f64,
) -> std::result::Result<OracleComparison, OracleMismatchError> {
    let mut failures = Vec::new();
    let mut deltas = Vec::with_capacity(oracle.taps.len());
    let mut min_observed_cosine = 1.0_f64;
    let mut min_observed_psnr_db = f64::INFINITY;

    if !min_cosine.is_finite() {
        failures.push(format!("invalid non-finite min_cosine threshold: {min_cosine}"));
    }
    if !min_psnr.is_finite() {
        failures.push(format!("invalid non-finite min_psnr threshold: {min_psnr}"));
    }

    // Report identity metadata verification (fail closed on empty or mismatched identity/settings).
    let oracle_model = oracle.model_id.trim();
    let candidate_model = candidate.model_id.trim();
    if oracle_model.is_empty() || candidate_model.is_empty() {
        failures.push(format!(
            "missing non-empty model_id: oracle {:?} vs candidate {:?}",
            oracle.model_id, candidate.model_id
        ));
    } else if oracle_model != candidate_model {
        failures.push(format!(
            "model_id mismatch: oracle {:?} vs candidate {:?}",
            oracle.model_id, candidate.model_id
        ));
    }

    let oracle_lane = oracle.lane.trim();
    let candidate_lane = candidate.lane.trim();
    if oracle_lane.is_empty() || candidate_lane.is_empty() {
        failures.push(format!(
            "missing non-empty lane: oracle {:?} vs candidate {:?}",
            oracle.lane, candidate.lane
        ));
    } else if oracle_lane != candidate_lane {
        failures.push(format!(
            "lane mismatch: oracle {:?} vs candidate {:?}",
            oracle.lane, candidate.lane
        ));
    }

    if oracle.seed != candidate.seed {
        failures.push(format!(
            "seed mismatch: oracle {} vs candidate {}",
            oracle.seed, candidate.seed
        ));
    }
    if oracle.width != candidate.width {
        failures.push(format!(
            "width mismatch: oracle {:?} vs candidate {:?}",
            oracle.width, candidate.width
        ));
    }
    if oracle.height != candidate.height {
        failures.push(format!(
            "height mismatch: oracle {:?} vs candidate {:?}",
            oracle.height, candidate.height
        ));
    }
    if oracle.frames != candidate.frames {
        failures.push(format!(
            "frames mismatch: oracle {:?} vs candidate {:?}",
            oracle.frames, candidate.frames
        ));
    }
    if oracle.steps != candidate.steps {
        failures.push(format!(
            "steps mismatch: oracle {:?} vs candidate {:?}",
            oracle.steps, candidate.steps
        ));
    }

    // Fail closed when expected taps are empty (0 comparisons MUST NEVER pass).
    if oracle.taps.is_empty() {
        failures.push(
            "oracle report contains 0 taps; parity comparison requires at least one expected tap"
                .to_owned(),
        );
    }
    if candidate.taps.is_empty() {
        failures.push(
            "candidate report contains 0 taps; parity comparison requires at least one candidate tap"
                .to_owned(),
        );
    }

    if oracle.taps.len() != candidate.taps.len() {
        failures.push(format!(
            "tap count mismatch: oracle has {}, candidate has {}",
            oracle.taps.len(),
            candidate.taps.len()
        ));
    }

    for (idx, o_tap) in oracle.taps.iter().enumerate() {
        let Some(c_tap) = candidate.taps.get(idx) else {
            failures.push(format!("missing candidate tap[{idx}] `{}`", o_tap.name));
            continue;
        };
        if o_tap.name.trim().is_empty() || o_tap.name != c_tap.name {
            failures.push(format!(
                "tap[{idx}] name mismatch: oracle `{}` vs candidate `{}`",
                o_tap.name, c_tap.name
            ));
            continue;
        }
        if o_tap.step != c_tap.step {
            failures.push(format!(
                "tap `{}` step mismatch: oracle {:?} vs candidate {:?}",
                o_tap.name, o_tap.step, c_tap.step
            ));
            continue;
        }
        if o_tap.shape != c_tap.shape
            || o_tap.numel != c_tap.numel
            || o_tap.sketch.len() != c_tap.sketch.len()
        {
            failures.push(format!(
                "tap `{}` shape mismatch: oracle {:?} (numel={}, sketch={}) vs candidate {:?} (numel={}, sketch={})",
                o_tap.name,
                o_tap.shape,
                o_tap.numel,
                o_tap.sketch.len(),
                c_tap.shape,
                c_tap.numel,
                c_tap.sketch.len()
            ));
            continue;
        }
        if o_tap.numel == 0 || o_tap.sketch.is_empty() {
            failures.push(format!(
                "tap `{}` has 0 elements (empty tensor/sketch cannot prove parity)",
                o_tap.name
            ));
            continue;
        }
        if o_tap.non_finite_count > 0 {
            failures.push(format!(
                "oracle tap `{}` contains {} non-finite value(s)",
                o_tap.name, o_tap.non_finite_count
            ));
        }
        if c_tap.non_finite_count > 0 {
            failures.push(format!(
                "candidate tap `{}` contains {} non-finite value(s)",
                c_tap.name, c_tap.non_finite_count
            ));
        }

        if o_tap.dtype != c_tap.dtype {
            failures.push(format!(
                "tap '{}' dtype mismatch: {} vs {}",
                o_tap.name, o_tap.dtype, c_tap.dtype
            ));
            continue;
        }
        if !o_tap.valid_summary() || !c_tap.valid_summary() {
            failures.push(format!("tap '{}' has invalid statistics, shape or sketch", o_tap.name));
            continue;
        }
        if (o_tap.l2_norm == 0.0) != (c_tap.l2_norm == 0.0) {
            failures.push(format!("tap '{}' zero energy mismatch", o_tap.name));
        }
        let cosine = cosine_similarity(&o_tap.sketch, &c_tap.sketch);
        let (psnr_db, max_abs_diff) = psnr_f32(&o_tap.sketch, &c_tap.sketch);
        let l2_norm_ratio = if o_tap.l2_norm > 0.0 {
            c_tap.l2_norm / o_tap.l2_norm
        } else if c_tap.l2_norm == 0.0 {
            1.0
        } else {
            f64::INFINITY
        };

        min_observed_cosine = min_observed_cosine.min(cosine);
        min_observed_psnr_db = min_observed_psnr_db.min(psnr_db);

        if cosine < min_cosine {
            failures.push(format!(
                "tap `{}` cosine {cosine:.6} < min_cosine {min_cosine:.6}",
                o_tap.name
            ));
        }
        if psnr_db < min_psnr {
            failures.push(format!(
                "tap `{}` PSNR {psnr_db:.2} dB < min_psnr {min_psnr:.2} dB (l2_ratio={l2_norm_ratio:.4})",
                o_tap.name
            ));
        }

        deltas.push(TapDelta {
            name: o_tap.name.clone(),
            cosine,
            psnr_db,
            l2_norm_ratio,
            max_abs_diff,
        });
    }

    let decode_psnr_db = match (&oracle.decoded_rgb, &candidate.decoded_rgb) {
        (Some(o_rgb), Some(c_rgb)) => {
            if o_rgb.is_empty() {
                failures.push("decoded RGB buffer is empty".to_owned());
                None
            } else if o_rgb.len() != c_rgb.len() {
                failures.push(format!(
                    "decoded RGB byte length mismatch: oracle {} vs candidate {}",
                    o_rgb.len(),
                    c_rgb.len()
                ));
                None
            } else {
                let psnr = psnr_u8(o_rgb, c_rgb);
                if psnr < min_psnr {
                    failures.push(format!(
                        "decoded RGB PSNR {psnr:.2} dB < min_psnr {min_psnr:.2} dB"
                    ));
                }
                Some(psnr)
            }
        }
        (Some(_), None) => {
            failures.push("candidate missing decoded RGB buffer present in oracle".to_owned());
            None
        }
        _ => None,
    };

    if deltas.is_empty() {
        min_observed_cosine = 0.0;
        min_observed_psnr_db = 0.0;
        if failures.is_empty() {
            failures.push(
                "0 tap comparisons completed; parity comparison requires at least one compared tap"
                    .to_owned(),
            );
        }
    }

    let comparison = OracleComparison {
        passed: failures.is_empty() && !deltas.is_empty(),
        min_observed_cosine,
        min_observed_psnr_db,
        decode_psnr_db,
        deltas,
        failures,
    };

    if comparison.passed {
        Ok(comparison)
    } else {
        Err(OracleMismatchError { comparison })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oracle_passes_identical_and_within_tolerance_and_catches_cfg_flip_and_dropped_quant_scale() {
        let base_latent: Vec<f32> = (0..64)
            .map(|i| ((i as f32) * 0.13).sin() * 1.5 + ((i as f32) * 0.07).cos() * 0.5)
            .collect();
        let uncond: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.09).cos() * 0.4).collect();
        let cond: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.11).sin() * 1.2).collect();
        let cfg_good: Vec<f32> = uncond
            .iter()
            .zip(cond.iter())
            .map(|(&u, &c)| u + 4.0 * (c - u))
            .collect();
        let rgb_good: Vec<u8> = (0..48).map(|i| ((i * 5 + 20) % 255) as u8).collect();

        let mut oracle_rec = TapRecorder::enabled();
        oracle_rec.record_f32("dit.block.0.out", Some(0), vec![1, 64], &base_latent);
        oracle_rec.record_f32("denoise.step.0.cfg", Some(0), vec![1, 64], &cfg_good);
        oracle_rec.set_decoded_rgb(rgb_good.clone());
        let oracle = oracle_rec.to_report("test-model", "bf16", 42);

        // 1. Identical candidate -> green!
        let ok_exact = compare_against_oracle(&oracle, &oracle, 0.999, 40.0)
            .expect("identical candidate must pass");
        assert!(ok_exact.passed);
        assert!((ok_exact.min_observed_cosine - 1.0).abs() < 1e-12);
        assert!(ok_exact.min_observed_psnr_db.is_infinite());

        // 2. Small numerical jitter within tolerance -> green!
        let mut near_rec = TapRecorder::enabled();
        let near_block: Vec<f32> = base_latent.iter().map(|&v| v + 1e-4).collect();
        let near_cfg: Vec<f32> = cfg_good.iter().map(|&v| v - 1e-4).collect();
        near_rec.record_f32("dit.block.0.out", Some(0), vec![1, 64], &near_block);
        near_rec.record_f32("denoise.step.0.cfg", Some(0), vec![1, 64], &near_cfg);
        near_rec.set_decoded_rgb(rgb_good.clone());
        let near = near_rec.to_report("test-model", "bf16", 42);
        let ok_near = compare_against_oracle(&oracle, &near, 0.999, 40.0)
            .expect("within-tolerance candidate must pass");
        assert!(ok_near.passed);
        assert!(ok_near.min_observed_cosine >= 0.999);

        // 3. Flipped CFG sign (`uncond - 4.0 * (cond - uncond)` instead of `+`) -> RED!
        let cfg_flipped: Vec<f32> = uncond
            .iter()
            .zip(cond.iter())
            .map(|(&u, &c)| u - 4.0 * (c - u))
            .collect();
        let mut flipped_rec = TapRecorder::enabled();
        flipped_rec.record_f32("dit.block.0.out", Some(0), vec![1, 64], &base_latent);
        flipped_rec.record_f32("denoise.step.0.cfg", Some(0), vec![1, 64], &cfg_flipped);
        flipped_rec.set_decoded_rgb(rgb_good.clone());
        let flipped = flipped_rec.to_report("test-model", "bf16", 42);
        let err_flip = compare_against_oracle(&oracle, &flipped, 0.999, 40.0)
            .expect_err("flipped CFG sign must fail oracle comparison loudly");
        assert!(!err_flip.comparison.passed);
        assert!(err_flip.comparison.min_observed_cosine < 0.0);

        // 4. Dropped quant scale (uniform 0.5x scaling: cosine stays 1.0, PSNR fails!) -> RED!
        let dropped_scale: Vec<f32> = base_latent.iter().map(|&v| v * 0.5).collect();
        let mut scale_rec = TapRecorder::enabled();
        scale_rec.record_f32("dit.block.0.out", Some(0), vec![1, 64], &dropped_scale);
        scale_rec.record_f32("denoise.step.0.cfg", Some(0), vec![1, 64], &cfg_good);
        scale_rec.set_decoded_rgb(rgb_good);
        let scaled = scale_rec.to_report("test-model", "bf16", 42);
        let err_scale = compare_against_oracle(&oracle, &scaled, 0.999, 40.0)
            .expect_err("dropped quant scale must fail oracle comparison via PSNR");
        assert!(!err_scale.comparison.passed);
        assert!(err_scale.comparison.min_observed_psnr_db < 40.0);
    }

    #[test]
    fn oracle_fails_closed_on_empty_reports_identity_mismatch_and_perturbation() {
        // Reproduces Codex `oracle_probe.rs`:
        // 1. Two empty reports (0 comparisons) -> MUST FAIL CLOSED!
        let empty_oracle = TapRecorder::disabled().to_report("m", "bf16", 1);
        let empty_candidate = TapRecorder::disabled().to_report("m", "bf16", 1);
        let err_empty = compare_against_oracle(&empty_oracle, &empty_candidate, 0.999, 40.0)
            .expect_err("two empty oracle reports (0 comparisons) must fail closed");
        assert!(!err_empty.comparison.passed);
        assert!(err_empty.comparison.deltas.is_empty());
        assert!(
            err_empty
                .comparison
                .failures
                .iter()
                .any(|f| f.contains("0 taps")),
            "expected empty-tap diagnostic, got: {:?}",
            err_empty.comparison.failures
        );

        // 2. Identical values tagged with mismatched model / lane / seed -> MUST FAIL CLOSED!
        let mut tap = TapRecorder::enabled();
        tap.record_f32("reference", Some(0), vec![3], &[1.0, 2.0, 3.0]);
        let report_a = tap.to_report("model-A", "bf16", 1);
        let report_b = tap.to_report("model-B", "fp8", 2);
        let err_identity = compare_against_oracle(&report_a, &report_b, 0.999, 40.0)
            .expect_err("mismatched model_id/lane/seed must fail closed");
        assert!(!err_identity.comparison.passed);
        assert!(
            err_identity
                .comparison
                .failures
                .iter()
                .any(|f| f.contains("model_id mismatch")),
            "expected model_id mismatch: {:?}",
            err_identity.comparison.failures
        );
        assert!(
            err_identity
                .comparison
                .failures
                .iter()
                .any(|f| f.contains("lane mismatch")),
            "expected lane mismatch: {:?}",
            err_identity.comparison.failures
        );
        assert!(
            err_identity
                .comparison
                .failures
                .iter()
                .any(|f| f.contains("seed mismatch")),
            "expected seed mismatch: {:?}",
            err_identity.comparison.failures
        );

        // 3. Individual metadata mismatches (model_id, lane, seed, dimensions, steps, tap step) -> FAIL!
        assert!(compare_against_oracle(&report_a, &tap.to_report("model-B", "bf16", 1), 0.999, 40.0).is_err());
        assert!(compare_against_oracle(&report_a, &tap.to_report("model-A", "fp8", 1), 0.999, 40.0).is_err());
        assert!(compare_against_oracle(&report_a, &tap.to_report("model-A", "bf16", 2), 0.999, 40.0).is_err());
        assert!(compare_against_oracle(&report_a, &tap.to_report("", "bf16", 1), 0.999, 40.0).is_err());

        let sized_a = report_a.clone().with_dimensions(1024, 1024).with_steps(20);
        let sized_wrong_dim = report_a.clone().with_dimensions(512, 512).with_steps(20);
        let sized_wrong_steps = report_a.clone().with_dimensions(1024, 1024).with_steps(4);
        assert!(compare_against_oracle(&sized_a, &sized_wrong_dim, 0.999, 40.0).is_err());
        assert!(compare_against_oracle(&sized_a, &sized_wrong_steps, 0.999, 40.0).is_err());
        assert!(compare_against_oracle(&sized_a, &report_a, 0.999, 40.0).is_err());

        let mut wrong_step_tap = TapRecorder::enabled();
        wrong_step_tap.record_f32("reference", Some(1), vec![3], &[1.0, 2.0, 3.0]);
        let err_step = compare_against_oracle(
            &report_a,
            &wrong_step_tap.to_report("model-A", "bf16", 1),
            0.999,
            40.0,
        )
        .expect_err("mismatched tap step index must fail closed");
        assert!(
            err_step
                .comparison
                .failures
                .iter()
                .any(|f| f.contains("step mismatch"))
        );

        // 4. Empty tensor tap (0 elements) -> MUST FAIL CLOSED!
        let mut zero_elem = TapRecorder::enabled();
        zero_elem.record_f32("reference", Some(0), vec![0], &[]);
        let zero_rep = zero_elem.to_report("model-A", "bf16", 1);
        assert!(compare_against_oracle(&zero_rep, &zero_rep, 0.999, 40.0).is_err());

        // 5. Intentional value perturbation -> MUST FAIL!
        let mut neg = TapRecorder::enabled();
        neg.record_f32("reference", Some(0), vec![3], &[-1.0, -2.0, -3.0]);
        let bad = neg.to_report("model-A", "bf16", 1);
        let err_neg = compare_against_oracle(&report_a, &bad, 0.999, 40.0)
            .expect_err("intentional perturbation must fail");
        assert!(!err_neg.comparison.passed);
        assert!(err_neg.comparison.min_observed_cosine < 0.0);

        // 6. Matched non-empty baseline vs candidate with matching identity/dimensions/steps -> PASS!
        let sized_match = tap
            .to_report("model-A", "bf16", 1)
            .with_dimensions(1024, 1024)
            .with_steps(20);
        let ok = compare_against_oracle(&sized_a, &sized_match, 0.999, 40.0)
            .expect("matched non-empty baseline and candidate must pass");
        assert!(ok.passed);
        assert_eq!(ok.deltas.len(), 1);
    }
}

#[cfg(test)]
mod validation_tests;
