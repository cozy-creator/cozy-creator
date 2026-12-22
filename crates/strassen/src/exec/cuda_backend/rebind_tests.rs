//! Use the same recorded graph, compiled plan and CPU backend across replacements.
use super::*;
use crate::SmArch;
use crate::author::{MemoryWeightResolver, Net};
use crate::exec::{HardwareBudget, compile_plan_ladder};
use std::sync::atomic::{AtomicI32, Ordering};

struct Source(AtomicI32);

impl WeightByteSource for Source {
    fn load_weight_bytes(&self, slot: &str, key: &str) -> Result<Vec<u8>, ExecError> {
        assert_eq!((slot, key), ("model", "projection.weight"));
        Ok((self.0.load(Ordering::Relaxed) as f32)
            .to_le_bytes()
            .to_vec())
    }
}

fn scalar_projection() -> impl Fn(&mut LiveExecBackend) -> f32 {
    let mut resolver = MemoryWeightResolver::new();
    resolver
        .insert_f32("model", "projection.weight", [1, 1])
        .unwrap();
    resolver
        .insert_f32("model", "projection.bias", [1])
        .unwrap();
    let graph = Net::record(
        &[("x", TensorDesc::contiguous([1, 1], DType::F32))],
        &resolver,
        |net, inputs| net.linear_bias("projection", inputs[0], 1),
    )
    .unwrap();
    let budget = HardwareBudget {
        usable_vram_bytes: 64 << 20,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 1.0,
    };
    let ladder = compile_plan_ladder(&graph, ExecTarget::CpuRef, &budget).unwrap();
    let inputs = BTreeMap::from([(graph.inputs[0], 1.0_f32.to_le_bytes().to_vec())]);
    move |backend| {
        let out = backend
            .execute_plan_with_graph_capture(&graph, ladder.primary().unwrap(), &inputs)
            .unwrap();
        assert_eq!(out.allocations_during_run, 0);
        f32::from_le_bytes(
            out.outputs[&graph.outputs[0]]
                .as_slice()
                .try_into()
                .unwrap(),
        )
    }
}

fn backend_with_bias() -> LiveExecBackend {
    let mut backend = LiveExecBackend::new(Engine::cpu(SmArch::Sm89));
    backend.insert_weight_f32("model", "projection.bias", &[0.0]);
    backend
}

#[test]
fn new_source_replaces_pinned_value_and_keeps_explicit_overrides() {
    let run = scalar_projection();
    let mut backend = backend_with_bias();
    backend.bind_weight_source(Arc::new(Source(AtomicI32::new(2))));
    assert_eq!(run(&mut backend), 2.0);
    assert_eq!(run(&mut backend), 2.0);
    assert_eq!(backend.stats().pinned_bytes_uploaded_last_run, 0);
    backend.bind_weight_source(Arc::new(Source(AtomicI32::new(-3))));
    assert_eq!(run(&mut backend), -3.0);
    assert_eq!(backend.stats().pinned_bytes_uploaded_last_run, 4);
    assert_eq!(run(&mut backend), -3.0);
    assert_eq!(backend.stats().pinned_bytes_uploaded_last_run, 0);
    assert_eq!(backend.stats().warm_prepare_hits, 2);
}

#[test]
fn same_provider_can_explicitly_publish_changed_contents() {
    let run = scalar_projection();
    let mut backend = backend_with_bias();
    let source = Arc::new(Source(AtomicI32::new(2)));
    backend.bind_weight_source(source.clone());
    assert_eq!(run(&mut backend), 2.0);
    source.0.store(-3, Ordering::Relaxed);
    backend.bind_weight_source(source);
    assert_eq!(run(&mut backend), -3.0);
}

#[test]
fn replacement_bytes_reload_only_the_changed_key() {
    let run = scalar_projection();
    let mut backend = backend_with_bias();
    backend.insert_weight_f32("model", "projection.weight", &[2.0]);
    assert_eq!(run(&mut backend), 2.0);
    backend.insert_weight_bytes(
        "model",
        "projection.weight",
        (-3.0_f32).to_le_bytes().to_vec(),
    );
    assert_eq!(run(&mut backend), -3.0);
    assert_eq!(backend.stats().pinned_bytes_uploaded_last_run, 4);

    // Neither a byte-identical replacement, an unrelated slot nor a shadowed
    // source affects the values required by this plan.
    backend.insert_weight_f32("model", "projection.weight", &[-3.0]);
    backend.insert_weight_f32("aux", "projection.weight", &[42.0]);
    backend.bind_weight_source(Arc::new(Source(AtomicI32::new(7))));
    assert_eq!(run(&mut backend), -3.0);
    assert_eq!(backend.stats().pinned_bytes_uploaded_last_run, 0);
}

#[test]
fn first_inline_override_supersedes_a_warm_source() {
    let run = scalar_projection();
    let mut backend = backend_with_bias();
    backend.bind_weight_source(Arc::new(Source(AtomicI32::new(2))));
    assert_eq!(run(&mut backend), 2.0);
    backend.insert_weight_f32("model", "projection.weight", &[-3.0]);
    assert_eq!(run(&mut backend), -3.0);
}

#[test]
fn rebind_invalidates_staged_offsets_but_reuses_the_ring() {
    let mut backend = backend_with_bias();
    let slot = SlotRef {
        slot: SlotId(0),
        generation: 1,
    };
    let weights = [
        WeightRef::new("model", "projection.weight", 4, WeightEncoding::F32),
        WeightRef::new("model", "projection.bias", 4, WeightEncoding::F32),
    ];
    let cap = usize::try_from(staged_weights_bytes(&weights).unwrap()).unwrap();
    backend.cpu_staged.insert(
        slot.slot,
        CpuStagedSlot {
            generation: 0,
            capacity_bytes: cap,
            storage: vec![0; cap],
            offsets: BTreeMap::new(),
        },
    );
    backend.bind_weight_source(Arc::new(Source(AtomicI32::new(2))));
    backend.weight_h2d(slot, &weights, 8).unwrap();
    let storage = backend.cpu_staged[&slot.slot].storage.as_ptr();
    backend.bind_weight_source(Arc::new(Source(AtomicI32::new(-3))));
    let read = |i| {
        resolve_cpu_weight_slice(
            &backend.cpu_pinned,
            &backend.cpu_staged,
            &weights[i],
            Some(slot),
        )
    };
    assert!(read(0).is_err());
    assert_eq!(read(1).unwrap(), &0.0_f32.to_le_bytes());
    let next = SlotRef {
        generation: 2,
        ..slot
    };
    backend.weight_h2d(next, &weights, 8).unwrap();
    let data = resolve_cpu_weight_slice(
        &backend.cpu_pinned,
        &backend.cpu_staged,
        &weights[0],
        Some(next),
    )
    .unwrap();
    assert_eq!(data, &(-3.0_f32).to_le_bytes());
    assert_eq!(backend.cpu_staged[&slot.slot].storage.as_ptr(), storage);
}
