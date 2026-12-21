use super::{OracleReport, TapRecorder, compare_against_oracle};

fn capture(values: &[f32]) -> OracleReport {
    let mut recorder = TapRecorder::enabled();
    recorder.record_f32("layer.out", Some(1), vec![values.len()], values);
    recorder.to_report("m", "bf16", 42)
}

#[test]
fn two_equally_truncated_sketches_do_not_prove_parity() {
    let mut truncated = capture(&[2., 1.]);
    truncated.taps[0].sketch.pop();
    assert!(compare_against_oracle(&truncated, &truncated, 0.99, 40.).is_err());
}

#[test]
fn validate_shape_against_actual_element_count_even_if_both_match() {
    let mut invalid = capture(&[2., 1.]);
    for shape in [vec![1], vec![2, 2], vec![usize::MAX, 2]] {
        invalid.taps[0].shape = shape;
        assert!(compare_against_oracle(&invalid, &invalid, 0.99, 40.).is_err());
    }
}

#[test]
fn reject_dtype_drift_even_if_values_are_equal() {
    let reference = capture(&[2., 1.]);
    let mut changed = reference.clone();
    changed.taps[0].dtype = "BF16".into();
    assert!(compare_against_oracle(&reference, &changed, 0.99, 40.).is_err());
}

#[test]
fn reject_nan_sketch_even_with_zero_nonfinite_count() {
    let reference = capture(&[2., 1.]);
    let mut changed = reference.clone();
    changed.taps[0].sketch[1] = f32::NAN;
    assert!(compare_against_oracle(&reference, &changed, 0.99, 40.).is_err());
}

#[test]
fn a_zero_energy_reference_cannot_hide_an_unsampled_error() {
    let reference = capture(&[0.; 1024]);
    assert!(compare_against_oracle(&reference, &reference, 0.99, 40.).is_ok());
    let mut values = [0.; 1024];
    values[1] = 1.;
    let changed = capture(&values);
    assert_eq!(reference.taps[0].sketch, changed.taps[0].sketch);
    assert!(compare_against_oracle(&reference, &changed, 0.99, 40.).is_err());
}

#[test]
fn malformed_summaries_cannot_mask_nan_or_overflow() {
    let reference = capture(&[2., 1.]);
    for norm in [f64::NAN, f64::INFINITY, -1.] {
        let mut changed = reference.clone();
        changed.taps[0].l2_norm = norm;
        assert!(compare_against_oracle(&reference, &changed, 0.99, 40.).is_err());
    }
}
