//! Checked numerical comparison helpers for conformance & kernel parity (`strassen::exec::metric`).
//!
//! Never uses `fold(0.0, f32::max)`, which silently swallows `NaN` (IEEE-754 `f32::max(0.0, NaN) == 0.0`).
//! Explicitly verifies length equality, rejects any non-finite element (`NaN`, `+inf`, `-inf`) in
//! either operand, and computes both exact max absolute difference and relative L2 error.
//!
//! Strictly `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

/// Checked numerical error summary between `actual` and `expected`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NumericDiff {
    pub max_abs_diff: f32,
    pub rel_l2_error: f64,
    pub max_abs_index: usize,
    pub count: usize,
}

/// Compare two `f32` slices strictly, rejecting length mismatches and ANY non-finite element
/// (`NaN` / `±Inf`) in either slice, returning both max absolute difference and relative L2 error.
pub fn checked_diff_f32(actual: &[f32], expected: &[f32]) -> Result<NumericDiff, String> {
    if actual.len() != expected.len() {
        return Err(format!(
            "length mismatch: actual {} != expected {}",
            actual.len(),
            expected.len()
        ));
    }
    let mut max_diff = 0.0_f64;
    let mut max_abs_index = 0usize;
    let mut err_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    for (idx, (&x, &y)) in actual.iter().zip(expected.iter()).enumerate() {
        if !x.is_finite() {
            return Err(format!("non-finite operand in actual at index {idx}: {x}"));
        }
        if !y.is_finite() {
            return Err(format!(
                "non-finite operand in expected at index {idx}: {y}"
            ));
        }
        let xf = f64::from(x);
        let yf = f64::from(y);
        let diff = (xf - yf).abs();
        if diff > max_diff {
            max_diff = diff;
            max_abs_index = idx;
        }
        err_sq += diff * diff;
        ref_sq += yf * yf;
    }
    let rel_l2_error = if ref_sq > 0.0 {
        err_sq.sqrt() / ref_sq.sqrt()
    } else if err_sq == 0.0 {
        0.0
    } else {
        err_sq.sqrt()
    };
    let max_abs_diff = max_diff as f32;
    if !max_abs_diff.is_finite() || !rel_l2_error.is_finite() {
        return Err(format!(
            "non-finite diff summary: max_abs_diff={max_abs_diff}, rel_l2_error={rel_l2_error}"
        ));
    }
    Ok(NumericDiff {
        max_abs_diff,
        rel_l2_error,
        max_abs_index,
        count: actual.len(),
    })
}

/// Checked maximum absolute difference rejecting length mismatches and any non-finite element.
pub fn checked_max_abs_diff_f32(actual: &[f32], expected: &[f32]) -> Result<f32, String> {
    checked_diff_f32(actual, expected).map(|d| d.max_abs_diff)
}

/// Checked exact byte-for-byte equality with actionable offset diagnostics.
pub fn checked_exact_bytes(actual: &[u8], expected: &[u8]) -> Result<(), String> {
    if actual.len() != expected.len() {
        return Err(format!(
            "byte length mismatch: actual {} != expected {}",
            actual.len(),
            expected.len()
        ));
    }
    for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        if a != e {
            return Err(format!(
                "byte mismatch at offset {idx}: actual=0x{a:02x} != expected=0x{e:02x} (len={})",
                actual.len()
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_nan_inf_and_length_mismatch() {
        assert!(checked_max_abs_diff_f32(&[1.0, f32::NAN], &[1.0, 2.0]).is_err());
        assert!(checked_max_abs_diff_f32(&[1.0, 2.0], &[1.0, f32::NAN]).is_err());
        assert!(checked_max_abs_diff_f32(&[f32::INFINITY], &[0.0]).is_err());
        assert!(checked_max_abs_diff_f32(&[0.0], &[f32::NEG_INFINITY]).is_err());
        assert!(checked_max_abs_diff_f32(&[1.0], &[1.0, 2.0]).is_err());
    }

    #[test]
    fn computes_exact_max_abs_and_rel_l2_and_exact_bytes() {
        let d = checked_diff_f32(&[1.0, 2.5, -3.0], &[1.0, 2.0, -3.0]).unwrap();
        assert_eq!(d.max_abs_diff, 0.5);
        assert_eq!(d.max_abs_index, 1);
        assert_eq!(d.count, 3);
        let expected_rel = 0.5 / (1.0_f64 + 4.0 + 9.0).sqrt();
        assert!((d.rel_l2_error - expected_rel).abs() < 1e-12);
        assert_eq!(
            checked_max_abs_diff_f32(&[1.0, 2.0], &[1.0, 2.0]).unwrap(),
            0.0
        );

        checked_exact_bytes(&[1, 2, 3], &[1, 2, 3]).unwrap();
        assert!(checked_exact_bytes(&[1, 2, 3], &[1, 9, 3]).is_err());
        assert!(checked_exact_bytes(&[1, 2], &[1, 2, 3]).is_err());
    }
}
