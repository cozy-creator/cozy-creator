//! BigVGAN weight folding and anti-aliasing filters.

use crate::{Error, Result};

/// Fold PyTorch `torch.nn.utils.weight_norm(..., dim=0)` at load time:
/// `w[i, ...] = (weight_g[i] / ||weight_v[i, ...]||_2) * weight_v[i, ...]`.
pub fn fold_weight_norm_dim0(
    weight_g: &[f32],
    weight_v: &[f32],
    dim0: usize,
    inner_stride: usize,
) -> Result<Vec<f32>> {
    let expected_v = dim0
        .checked_mul(inner_stride)
        .ok_or_else(|| Error::Config("fold_weight_norm_dim0: size overflow".into()))?;
    if weight_g.len() != dim0 || weight_v.len() != expected_v {
        return Err(Error::Config(format!(
            "fold_weight_norm_dim0: len mismatch g={} (exp {dim0}), v={} (exp {expected_v})",
            weight_g.len(),
            weight_v.len()
        )));
    }
    let mut folded = vec![0.0f32; expected_v];
    for i in 0..dim0 {
        let row = &weight_v[i * inner_stride..(i + 1) * inner_stride];
        let norm = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt();
        let scale = if norm > 0.0 { f64::from(weight_g[i]) / norm } else { 0.0 };
        for (o, &v) in folded[i * inner_stride..(i + 1) * inner_stride].iter_mut().zip(row) {
            *o = (f64::from(v) * scale) as f32;
        }
    }
    Ok(folded)
}

/// Kaiser-windowed sinc low-pass filter (`[kernel_size]`) matching `alias-free-torch`.
pub fn kaiser_sinc_filter1d(cutoff: f64, half_width: f64, kernel_size: usize) -> Vec<f32> {
    fn bessel_i0(x: f64) -> f64 {
        let q = (0.5 * x) * (0.5 * x);
        let (mut sum, mut term) = (1.0f64, 1.0f64);
        for k in 1..=50 {
            term *= q / ((k * k) as f64);
            sum += term;
            if term <= 1e-16 * sum { break; }
        }
        sum
    }
    if kernel_size == 0 { return Vec::new(); }
    let half = (kernel_size / 2) as f64;
    let atten = 2.285 * (half - 1.0) * std::f64::consts::PI * (4.0 * half_width) + 7.95;
    let beta = if atten > 50.0 {
        0.1102 * (atten - 8.7)
    } else if atten >= 21.0 {
        0.5842 * (atten - 21.0).powf(0.4) + 0.07886 * (atten - 21.0)
    } else {
        0.0
    };
    let denom = bessel_i0(beta);
    let mut sum = 0.0f64;
    let raw: Vec<f64> = (0..kernel_size).map(|n| {
        let w = if kernel_size == 1 { 1.0 } else {
            let r = 2.0 * (n as f64) / ((kernel_size - 1) as f64) - 1.0;
            bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / denom
        };
        let t = (n as f64) - half + if kernel_size.is_multiple_of(2) { 0.5 } else { 0.0 };
        let x = 2.0 * cutoff * t;
        let sinc = if x.abs() < 1e-12 { 1.0 } else { let p = std::f64::consts::PI * x; p.sin() / p };
        let v = 2.0 * cutoff * w * sinc;
        sum += v;
        v
    }).collect();
    let inv = if sum.abs() > 0.0 { 1.0 / sum } else { 1.0 };
    raw.into_iter().map(|v| (v * inv) as f32).collect()
}
