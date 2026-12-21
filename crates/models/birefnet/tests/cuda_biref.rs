//! Remote control for BiRefNet's full alpha forward on public backends.
#![cfg(feature = "cuda")]
#![forbid(unsafe_code)]
use birefnet::{BiRefNet, BiRefNetConfig};
use strassen::{Engine, EngineConfig, SmArch};

#[test]
#[ignore = "requires a live CUDA worker with matching sidecar"]
fn birefnet_alpha_matches_reference() {
    let cfg = BiRefNetConfig::tiny_test();
    let (h, w) = (32, 32);
    let grid: Vec<f32> = (0..3 * h * w)
        .map(|i| ((i * 11 + 7) % 41) as f32 / 20.0 - 1.0)
        .collect();
    let mut cpu = BiRefNet::synthetic(Engine::cpu(SmArch::Sm86), cfg.clone(), 7).unwrap();
    let expected = cpu.forward_alpha_nchw(&grid, h, w, None).unwrap().0;
    let engine = Engine::cuda(EngineConfig::default()).unwrap();
    let mut gpu = BiRefNet::synthetic(engine.clone(), cfg, 7).unwrap();
    assert_eq!(expected.len(), h * w);
    let (actual, execution) = gpu.forward_alpha_nchw(&grid, h, w, None).unwrap();
    assert_eq!(actual.len(), expected.len());
    assert_eq!(execution.exec.allocations_during_run, 0);
    assert!(
        actual
            .iter()
            .chain(&expected)
            .all(|v| (0.0..=1.0).contains(v))
    );
    let error = actual
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    eprintln!("BiRefNet max absolute alpha error {error}, count {}", h * w);
    assert!(error < 1.0 / 255.0, "diverged by at least one alpha level");
    let warm = gpu.forward_alpha_nchw(&grid, h, w, None).unwrap().0;
    assert_eq!(actual, warm);
    assert_eq!(gpu.backend().stats().pinned_bytes_uploaded_last_run, 0);
}
