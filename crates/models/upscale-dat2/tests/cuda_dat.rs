//! Remote control for the public DAT2 backend, including a padded right edge.
#![cfg(feature = "cuda")]
#![forbid(unsafe_code)]
use strassen::{Engine, EngineConfig, SmArch};
use upscale_dat2::{Dat2Config, Dat2Model};

#[test]
#[ignore = "requires a live CUDA worker with matching sidecar"]
fn dat2_padded_forward_matches_reference() {
    let cfg = Dat2Config::tiny_test();
    let (h, w) = (12, 10);
    let expected_len = cfg.in_chans * h * w * cfg.scale * cfg.scale;
    let grid: Vec<f32> = (0..cfg.in_chans * h * w)
        .map(|i| ((i * 11 + 7) % 41) as f32 / 40.0)
        .collect();
    let mut cpu = Dat2Model::synthetic(Engine::cpu(SmArch::Sm86), cfg.clone(), 7).unwrap();
    let expected = cpu.forward_nchw(&grid, h, w, None).unwrap();
    let engine = Engine::cuda(EngineConfig::default()).unwrap();
    let mut gpu = Dat2Model::synthetic(engine.clone(), cfg, 7).unwrap();
    assert_eq!(expected.len(), expected_len);
    let actual = gpu.forward_nchw(&grid, h, w, None).unwrap();
    assert_eq!(actual.len(), expected.len());
    assert!(actual.iter().chain(&expected).all(|v| v.is_finite()));
    let error = actual
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    eprintln!("DAT2 max absolute FP32 error {error}, count {expected_len}");
    assert!(error < 1.0 / 255.0, "diverged by at least one output level");
    let warm = gpu.forward_nchw(&grid, h, w, None).unwrap();
    assert_eq!(actual, warm);
    assert_eq!(gpu.backend().stats().pinned_bytes_uploaded_last_run, 0);
}
