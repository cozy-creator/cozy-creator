//! Small deterministic weights through the real BF16 Klein forward on CUDA.
#![cfg(feature = "cuda")]
#![forbid(unsafe_code)]
use flux_3_klein::{
    Flux3KleinConfig, encode_rope_tables_f32, joint_position_ids, populate_synthetic_klein_weights,
    record_flux3_klein_graph, timestep_sinusoidal_bf16,
};
use std::collections::BTreeMap;
use strassen::{
    DType, Engine,
    author::{decode_f32_slice, encode_f32_slice},
    exec::{CudaExecBackend, HardwareBudget, OomStepDownRunner, ResidencyMode},
};

#[test]
#[ignore = "requires a CUDA worker and matching sidecar"]
fn klein_forward_cuda_replay_matches_eager_for_changing_inputs() {
    let cfg = Flux3KleinConfig {
        dim: 256,
        num_heads: 2,
        joint_attention_dim: 128,
        num_mode_blocks: 2,
        num_single_blocks: 2,
        ..Flux3KleinConfig::distilled()
    };
    let (img_tokens, txt_tokens) = (4usize, 2usize);
    let positions = joint_position_ids(2, 2, txt_tokens, &[]);
    let (cos_bytes, sin_bytes) =
        encode_rope_tables_f32(&positions, &cfg.axes_dims_rope, cfg.rope_theta).unwrap();
    let text_bytes = encode_f32_slice(
        &vec![0.05_f32; txt_tokens * cfg.joint_attention_dim],
        DType::Bf16,
    )
    .unwrap();
    let t_sin = timestep_sinusoidal_bf16(0.8, cfg.timestep_channels).unwrap();
    let t_zero = timestep_sinusoidal_bf16(0.0, cfg.timestep_channels).unwrap();
    let t_target = timestep_sinusoidal_bf16(0.6, cfg.timestep_channels).unwrap();

    let engine = Engine::cuda(strassen::engine::EngineConfig::default()).unwrap();
    let mut backend_full = CudaExecBackend::new(engine.clone());
    let resolver =
        populate_synthetic_klein_weights(&cfg, 31, DType::Bf16, &mut backend_full).unwrap();
    let graph =
        record_flux3_klein_graph(&cfg, img_tokens, txt_tokens, 0, DType::Bf16, &resolver).unwrap();
    assert_eq!(
        graph.blocks.len(),
        2 * cfg.num_mode_blocks + cfg.num_single_blocks
    );

    let mut inputs = BTreeMap::new();
    for (&vid, b) in graph.inputs[1..]
        .iter()
        .zip([text_bytes, t_sin, t_zero, cos_bytes, sin_bytes, t_target])
    {
        inputs.insert(vid, b);
    }

    let open_budget = HardwareBudget {
        usable_vram_bytes: 256 << 20,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 3,
        block_compute_ms_hint: 5.0,
    };
    let ladder = strassen::author::compile_plan_for(&graph, &backend_full, &open_budget).unwrap();
    assert_eq!(
        ladder.primary().unwrap().residency_mode,
        ResidencyMode::FullResident
    );
    let mut eager = CudaExecBackend::new(engine.clone());
    populate_synthetic_klein_weights(&cfg, 31, DType::Bf16, &mut eager).unwrap();
    backend_full.config_mut().enable_cuda_graphs = true;
    let mut previous = None;
    for value in [0.15, -0.25, 0.375] {
        inputs.insert(
            graph.inputs[0],
            encode_f32_slice(&vec![value; img_tokens * cfg.in_channels], DType::Bf16).unwrap(),
        );
        let expected = OomStepDownRunner::run(&graph, &ladder, &mut eager, &inputs)
            .unwrap()
            .0;
        let replay = OomStepDownRunner::run(&graph, &ladder, &mut backend_full, &inputs)
            .unwrap()
            .0;
        eprintln!("Klein {value}: {:?}", backend_full.stats());
        assert_eq!(expected.outputs, replay.outputs);
        let bytes = &replay.outputs[&graph.outputs[0]];
        assert!(
            decode_f32_slice(bytes, DType::Bf16)
                .unwrap()
                .iter()
                .all(|v| v.is_finite())
        );
        assert_ne!(previous.as_ref(), Some(bytes));
        previous = Some(bytes.clone());
    }
    assert_eq!(backend_full.stats().cuda_graph_captures, 1);
    assert_eq!(backend_full.stats().cuda_graph_replays, 2);
    assert_eq!(backend_full.stats().cuda_graph_fallbacks, 0);
}
