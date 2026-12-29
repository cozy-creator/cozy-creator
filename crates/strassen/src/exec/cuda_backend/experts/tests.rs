//! Live CUDA tests of experts in slots; without a GPU each says so and passes.

use std::cell::Cell;
use std::time::Instant;

use super::*;
use crate::author::{CheckpointWeightStore, compile_plan_for};
use crate::exec::cuda_backend::cr444_runtime_safety_tests::CUDA_LIVE_TEST_LOCK;
use crate::exec::expert_slots::{HEADER, SlotLayers};
use crate::exec::expert_slots::tests::{DIM, EXPERTS, TOP_K, budget, graph, graph_of, graph_of_two, mixture, mixture_of, noise, two_mixtures};

thread_local! {
    /// After how many more copies a run stops, just before the next one: the table is changed by then.
    static STOP_AFTER: Cell<Option<usize>> = const { Cell::new(None) };
}

pub(super) fn stop_before_a_copy() -> Result<(), ExecError> {
    match STOP_AFTER.take() {
        Some(0) => return Err(ExecError::Cancelled),
        left => STOP_AFTER.set(left.map(|n| n - 1)),
    }
    Ok(())
}

const SLOTS: usize = 8;

fn gpu(test: &str) -> Option<Arc<Engine>> {
    let engine = Engine::cuda(crate::EngineConfig::default()).ok();
    if engine.is_none() {
        eprintln!("[skip] {test}: no CUDA GPU");
    }
    engine
}

fn backend(engine: &Arc<Engine>, store: &Arc<CheckpointWeightStore>, capture: bool) -> LiveExecBackend {
    let config = LiveBackendConfig { enable_cuda_graphs: capture, ..LiveBackendConfig::default() };
    let mut be = LiveExecBackend::with_config(Arc::clone(engine), config);
    be.bind_weight_source(Arc::clone(store) as _);
    be
}

fn run(be: &mut LiveExecBackend, g: &OpGraph, x: &[f32]) -> Result<Vec<f32>, ExecError> {
    let plan = compile_plan_for(g, be, &budget()).unwrap().primary().unwrap().clone();
    let x = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out = be.execute_plan_with_graph_capture(g, &plan, &BTreeMap::from([(g.inputs[0], x)]))?;
    let bytes = &out.outputs[&g.outputs[0]];
    Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn input(tokens: usize, seed: &mut u64) -> Vec<f32> {
    (0..tokens * DIM).map(|_| (noise(seed) % 2001) as f32 / 1000.0 - 1.0).collect()
}

#[test]
fn slots_give_what_all_experts_on_the_card_give() {
    let _cuda = CUDA_LIVE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(engine) = gpu("slots_give_what_all_experts_on_the_card_give") else { return };
    // Few slots, and nearly one for each expert.
    for slots in [SLOTS, EXPERTS - 4] {
        slots_give_the_same(&engine, slots);
    }
}

fn slots_give_the_same(engine: &Arc<Engine>, slots: usize) {
    let (store, mut seed) = (mixture(), 7);
    let (mut all, mut some) = (backend(engine, &store, true), backend(engine, &store, true));
    for tokens in [40, 1, 3, 8, 200, 1] {
        let whole = graph(&store, tokens);
        let part = whole.clone().with_expert_slots(SlotLayers::every(slots)).unwrap();
        for step in 0..12 {
            let x = input(tokens, &mut seed);
            let (want, got) = (run(&mut all, &whole, &x).unwrap(), run(&mut some, &part, &x).unwrap());
            if tokens == 8 && tokens * TOP_K > slots {
                // Done as twice four tokens, and the kernel rounds by how many it does at once.
                let largest = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                assert!(want.iter().zip(&got).all(|(a, b)| (a - b).abs() <= largest * 1e-5), "step {step}");
            } else {
                assert_eq!(want, got, "{slots} slots, {tokens} tokens, step {step}");
            }
        }
    }
    assert!(some.stats().cuda_graph_replays > 20, "the slots change inside a captured graph");
    let (_, copied, picked, bytes) = some.expert_copies().unwrap().remove(0);
    assert_eq!(some.expert_bytes_copied(&graph(&store, 1).expert_layers()), [u64::from(copied) * bytes]);
    let picks = 12 * TOP_K * (40 + 1 + 3 + 8 + 200 + 1);
    assert_eq!(picked as usize, picks);
    let least = if slots == SLOTS { 100 } else { slots as u32 };
    assert!(copied >= least && copied < picked, "{copied} copied of {picked}");
}

/// A store whose weights lie in files, each in two pieces, as a checkpoint's chunks cut them.
struct InFiles(Arc<CheckpointWeightStore>, tempfile::TempDir);

impl InFiles {
    fn path(&self, weight: &WeightRef) -> std::path::PathBuf {
        self.1.path().join(format!("{}-{}", weight.slot, weight.key))
    }
}

impl WeightByteSource for InFiles {
    fn load_weight_bytes(&self, slot: &str, key: &str) -> Result<Vec<u8>, ExecError> {
        self.0.load_weight_bytes(slot, key)
    }

    fn serves_packed_encoding(&self, encoding: WeightEncoding) -> bool {
        self.0.serves_packed_encoding(encoding)
    }

    fn checkpoint_spans_for_ref(&self, weight: &WeightRef) -> Result<Option<Vec<WeightSpan>>, ExecError> {
        let (path, bytes) = (self.path(weight), self.0.load_weight_bytes_for_ref(weight)?);
        if !path.exists() {
            std::fs::write(&path, &bytes).unwrap();
        }
        let file = Arc::new(std::fs::File::open(path).unwrap());
        let cut = bytes.len() / 3 + 1;
        let part = |offset: usize, length| WeightSpan::FileSlice { file: Arc::clone(&file), offset: offset as u64, length };
        Ok(Some(vec![part(0, cut), part(cut, bytes.len() - cut)]))
    }
}

/// Alone in a captured step, several tokens at once, and prompts in waves, in two layers whose experts differ in size. The same numbers as
/// with all experts on the card, and once again after files couldn't be read.
#[test]
fn experts_from_the_file_give_what_all_on_the_card_give() {
    let _cuda = CUDA_LIVE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(engine) = gpu("experts_from_the_file_give_what_all_on_the_card_give") else { return };
    let (store, mut seed) = (two_mixtures(), 41);
    let files = Arc::new(InFiles(Arc::clone(&store), tempfile::tempdir().unwrap()));
    let (mut all, mut some) = (backend(&engine, &store, true), backend(&engine, &store, true));
    some.bind_weight_source(Arc::clone(&files) as _);
    let layers = graph_of_two(&store, 1).expert_layers();
    assert!(layers.len() == 2 && layers[0].slots.stride != layers[1].slots.stride);
    assert!(some.experts_are_in_files(&layers) && !all.experts_are_in_files(&layers));
    let counted = || varena::global_pinned_host_budget().used_bytes();
    some.experts_in_file = true;
    let mut same = |all: &mut LiveExecBackend, some: &mut LiveExecBackend, tokens: usize, what: &str| {
        let whole = graph_of_two(&store, tokens);
        let part = whole.clone().with_expert_slots(SlotLayers::every(SLOTS)).unwrap();
        for step in 0..12 {
            let x = input(tokens, &mut seed);
            let want = run(all, &whole, &x).unwrap();
            assert!(want.iter().all(|v| v.is_finite()));
            assert_eq!(want, run(some, &part, &x).unwrap(), "{what}: {tokens} tokens, step {step}");
        }
    };
    for tokens in [40, 1, 3, 200, 1] {
        same(&mut all, &mut some, tokens, "from the file");
    }
    assert!(some.stats().cuda_graph_replays > 20, "the host's part is inside a captured graph");
    assert!(!some.has_experts_in_ram(&layers[0]) && some.expert_bytes_in_ram() == 0 && !some.keeps_experts_in_ram());

    // Both layers meet it in one run, and only that run ends for it.
    let part = graph_of_two(&store, 1).with_expert_slots(SlotLayers::every(SLOTS)).unwrap();
    let broken = [&layers[0], &layers[1]].map(|layer| files.path(&layer.weights.up_proj));
    let whole = broken.each_ref().map(|path| std::fs::read(path).unwrap());
    for path in &broken {
        std::fs::File::options().write(true).open(path).unwrap().set_len(0).unwrap();
    }
    let mut other = 43;
    let failed = (0..40).find_map(|_| run(&mut some, &part, &input(1, &mut other)).err());
    assert!(failed.is_some(), "a step computed without its experts");
    for (path, bytes) in broken.iter().zip(whole) {
        std::fs::write(path, bytes).unwrap();
    }
    same(&mut all, &mut some, 1, "after a failure");

    // The model leaves the card: nothing of it stays locked. It comes back, and then RAM has room for its experts.
    let with_way = counted();
    some.evict_pinned_to_free_bytes(u64::MAX);
    assert!(counted() < with_way && some.expert_file_way.is_none());
    same(&mut all, &mut some, 1, "loaded again");
    some.experts_in_file = false;
    some.keep_experts(part.expert_weights());
    assert!(some.expert_file_way.is_none());
    same(&mut all, &mut some, 1, "from RAM, in as many slots");
    assert!(some.has_experts_in_ram(&layers[0]) && some.has_experts_in_ram(&layers[1]));
}

/// Few tokens go through ggml's matrix-vector kernel in the router, nine through cuBLASLt.
#[test]
fn a_router_of_either_type_picks_for_few_tokens_what_it_picks_for_many() {
    let _cuda = CUDA_LIVE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(engine) = gpu("a_router_of_either_type_picks_for_few_tokens_what_it_picks_for_many") else { return };
    const WIDE: usize = 1024;
    for router in [WeightEncoding::F32, WeightEncoding::Bf16] {
        let (store, mut seed) = (mixture_of(WIDE, router), 31);
        let mut be = backend(&engine, &store, true);
        let mut run = |tokens: usize, x: &[u16]| -> Vec<f32> {
            let g = graph_of(&store, tokens, WIDE, DType::Bf16);
            let plan = compile_plan_for(&g, &be, &budget()).unwrap().primary().unwrap().clone();
            let x = x[..tokens * WIDE].iter().flat_map(|v| v.to_le_bytes()).collect();
            let out = be.execute_plan_with_graph_capture(&g, &plan, &BTreeMap::from([(g.inputs[0], x)])).unwrap();
            let bytes = &out.outputs[&g.outputs[0]];
            bytes.chunks_exact(2).map(|c| bf16_bits_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect()
        };
        for step in 0..4 {
            let x: Vec<u16> =
                (0..9 * WIDE).map(|_| f32_to_bf16_bits((noise(&mut seed) % 2001) as f32 / 1000.0 - 1.0)).collect();
            let many = run(9, &x);
            let largest = many.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            assert!(largest > 0.0);
            for tokens in [1, 3, 7] {
                let off = run(tokens, &x).iter().zip(&many).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
                assert!(off <= largest * 0.03, "{router:?} router, {tokens} tokens, step {step}: {off} of {largest}");
            }
        }
    }
}

/// Fails without the emptying in `begin_run`.
#[test]
fn a_step_stopped_before_its_copies_spoils_no_later_one() {
    let _cuda = CUDA_LIVE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(engine) = gpu("a_step_stopped_before_its_copies_spoils_no_later_one") else { return };
    let (store, mut seed) = (mixture(), 11);
    let (mut all, mut some) = (backend(&engine, &store, false), backend(&engine, &store, false));
    // A token, and a prompt in its second wave.
    for (tokens, copies) in [(1, 0), (40, SLOTS + 3)] {
        let whole = graph(&store, tokens);
        let slots = whole.clone().with_expert_slots(SlotLayers::every(SLOTS)).unwrap();
        for step in 0..40 {
            let x = input(tokens, &mut seed);
            if step % 4 == 3 {
                STOP_AFTER.set(Some(copies));
                assert!(matches!(run(&mut some, &slots, &x), Err(ExecError::Cancelled)));
            }
            let (want, got) = (run(&mut all, &whole, &x).unwrap(), run(&mut some, &slots, &x).unwrap());
            assert_eq!(want, got, "{tokens} tokens, step {step}");
        }
    }
}

#[test]
fn experts_come_back_after_they_left_the_card() {
    let _cuda = CUDA_LIVE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(engine) = gpu("experts_come_back_after_they_left_the_card") else { return };
    let (store, mut seed) = (mixture(), 19);
    let whole = graph(&store, 1);
    let slots = whole.clone().with_expert_slots(SlotLayers::every(SLOTS)).unwrap();
    let (mut all, mut some) = (backend(&engine, &store, true), backend(&engine, &store, true));
    for step in 0..24 {
        if step % 6 == 5 {
            some.reclaim_idle_storage(usize::MAX);
            assert!(some.expert_copies().unwrap().is_empty());
        }
        let x = input(1, &mut seed);
        assert_eq!(run(&mut all, &whole, &x).unwrap(), run(&mut some, &slots, &x).unwrap(), "step {step}");
    }
}

/// Fails if a room serves a graph with another number of slots: four tokens can pick eight experts.
#[test]
fn another_number_of_slots_takes_another_room() {
    let _cuda = CUDA_LIVE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(engine) = gpu("another_number_of_slots_takes_another_room") else { return };
    let (store, mut seed) = (mixture(), 23);
    let whole = graph(&store, 4);
    let few = whole.clone().with_expert_slots(SlotLayers::every(4)).unwrap();
    let more = whole.clone().with_expert_slots(SlotLayers::every(8)).unwrap();
    let (mut all, mut some) = (backend(&engine, &store, true), backend(&engine, &store, true));
    for round in 0..3 {
        for _ in 0..6 {
            run(&mut some, &few, &input(4, &mut seed)).unwrap();
        }
        for step in 0..6 {
            let x = input(4, &mut seed);
            let (want, got) = (run(&mut all, &whole, &x).unwrap(), run(&mut some, &more, &x).unwrap());
            assert_eq!(want, got, "round {round}, step {step}");
        }
        assert_eq!(some.expert_copies().unwrap().len(), 1, "one room a layer");
    }
}

/// The host never asks for more experts than there are slots. If it did, the step would have to fail, not be wrong.
#[test]
fn a_step_with_too_few_slots_fails() {
    let _cuda = CUDA_LIVE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(engine) = gpu("a_step_with_too_few_slots_fails") else { return };
    let (store, mut seed) = (mixture(), 29);
    let whole = graph(&store, 4);
    let slots = whole.clone().with_expert_slots(SlotLayers::every(SLOTS)).unwrap();
    for capture in [false, true] {
        let (mut all, mut some) = (backend(&engine, &store, capture), backend(&engine, &store, capture));
        for step in 0..12 {
            let x = input(4, &mut seed);
            if step % 4 == 3 {
                let stream = engine.cuda_inner().unwrap().compute_stream();
                let state = some.cuda_state.as_ref().unwrap();
                let (_, room) = state.pinned.iter().find(|(_, held)| held.experts.is_some()).unwrap();
                room.buf.upload_at_sync(0, &SlotTable::empty(TOP_K, EXPERTS).to_bytes(), stream).unwrap();
                let short = run(&mut some, &slots, &x).unwrap_err().to_string();
                assert!(short.contains("more experts than the 8 slots"), "{short}");
            }
            assert_eq!(run(&mut all, &whole, &x).unwrap(), run(&mut some, &slots, &x).unwrap(), "step {step}");
        }
    }
}

#[test]
fn the_experts_in_ram_are_counted_until_the_model_goes() {
    let _cuda = CUDA_LIVE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(engine) = gpu("the_experts_in_ram_are_counted_until_the_model_goes") else { return };
    let (store, mut seed) = (mixture(), 13);
    let slots = graph(&store, 1).with_expert_slots(SlotLayers::every(SLOTS)).unwrap();
    let experts = {
        let (_, (room, ..)) = slots.expert_rooms().into_iter().next().unwrap();
        room.stride as usize * EXPERTS
    };
    let counted = || varena::global_pinned_host_budget().used_bytes();
    let before = counted();
    let mut be = backend(&engine, &store, true);
    run(&mut be, &slots, &input(1, &mut seed)).unwrap();
    let held = counted();
    assert!(held >= before + experts, "{held} bytes counted, {before} before, {experts} of experts");
    for _ in 0..4 {
        run(&mut be, &slots, &input(1, &mut seed)).unwrap();
    }
    assert_eq!(counted(), held);
    // Another number of slots finds them there; all on the card needs none.
    for count in [SLOTS / 2, SLOTS] {
        let other = graph(&store, 1).with_expert_slots(SlotLayers::every(count)).unwrap();
        run(&mut be, &other, &input(1, &mut seed)).unwrap();
        assert_eq!(counted(), held, "{count} slots");
    }
    run(&mut be, &graph(&store, 1), &input(1, &mut seed)).unwrap();
    assert!(counted() <= held - experts && be.expert_copies().unwrap().is_empty());
    run(&mut be, &slots, &input(1, &mut seed)).unwrap();
    assert_eq!((counted(), be.stats().pinned_weights_evicted_total), (held, 0));
    be.reclaim_idle_storage(usize::MAX);
    assert!(counted() + experts <= held, "given back when the weights leave the card");
    run(&mut be, &slots, &input(1, &mut seed)).unwrap();
    drop(be);
    assert_eq!(counted(), before);
}

/// Fails if the pages of weights that left still count: each step would push out more of them.
#[test]
fn weights_that_left_the_card_are_not_counted() {
    let _cuda = CUDA_LIVE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(engine) = gpu("weights_that_left_the_card_are_not_counted") else { return };
    let (store, mut seed) = (mixture(), 41);
    let mut be = backend(&engine, &store, true);
    run(&mut be, &graph(&store, 1), &input(1, &mut seed)).unwrap();
    let before = be.uncounted_bytes();
    assert!(be.evict_pinned_to_free_bytes(u64::MAX) > 0);
    assert!(be.uncounted_bytes() <= before);
}

/// Fails if the readers' threads don't know the call's flag.
#[test]
fn reading_the_experts_stops_with_the_call() {
    let parts = [(LoadedWeightBytes::ReadonlyArc(Arc::new(vec![7u8; 64 * EXPERTS])), 64)];
    let budget = varena::PinnedHostBudget::with_limit(1 << 20);
    let mut ram = RamToLock::try_alloc(128 * EXPERTS, &budget).unwrap();
    let mut read = |stopped: bool| {
        let flag = Arc::new(std::sync::atomic::AtomicBool::new(stopped));
        cancel::with_request_cancellation(flag, || fill(&parts, 128, ram.as_uninit()).map(|_| ()))
    };
    assert_eq!(read(true), Err(ExecError::Cancelled));
    assert_eq!(read(false), Ok(()));
}

/// Fails if the copy leaves a part out, puts it in another place, or takes the experts from the file again.
#[test]
fn experts_on_the_card_are_copied_when_they_get_slots() {
    let _cuda = CUDA_LIVE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(engine) = gpu("experts_on_the_card_are_copied_when_they_get_slots") else { return };
    let (store, mut seed) = (mixture(), 31);
    let whole = graph(&store, 4);
    let slots = whole.clone().with_expert_slots(SlotLayers::every(SLOTS)).unwrap();
    let (mut all, mut some) = (backend(&engine, &store, true), backend(&engine, &store, true));
    // Each takes a buffer to load with, which counts as well.
    for be in [&mut all, &mut some] {
        run(be, &whole, &input(4, &mut seed)).unwrap();
    }
    assert!(!some.keeps_experts_in_ram());
    let (_, (room, ..)) = slots.expert_rooms().into_iter().next().unwrap();
    let experts = room.stride as usize * EXPERTS;
    let counted = || varena::global_pinned_host_budget().used_bytes();
    let before = counted();
    some.keep_experts(slots.expert_weights());
    assert_eq!(counted(), before + experts);
    assert!(some.has_experts_in_ram(&whole.expert_layers()[0]));
    let (weights, ..) = slots.expert_weights().next().unwrap();
    let copied = &some.cuda_state.as_ref().unwrap().experts_in_ram[&weights.up_proj.scoped_cache_key()];
    let cuda = engine.cuda_inner().unwrap();
    let read = read(cuda, room, weights, EXPERTS, None, |w| load_weight_for_dma_ref(&some.host_weights, Some(&*store), w)).unwrap();
    let (Lie::Locked(copied), Lie::Locked(again)) = (&copied.lie, &read.lie) else { panic!("not in RAM") };
    assert!(copied.as_slice() == again.as_slice(), "as read from the file");
    drop(read);
    for step in 0..24 {
        let x = input(4, &mut seed);
        assert_eq!(run(&mut all, &whole, &x).unwrap(), run(&mut some, &slots, &x).unwrap(), "step {step}");
    }
    assert!(some.keeps_experts_in_ram());
    // They wait there while their layers are streamed, and need not once all are on the card.
    for (streamed, left) in [(true, experts), (false, 0)] {
        some.experts_streamed = streamed;
        some.keep_experts(whole.expert_weights());
        assert_eq!((counted(), some.expert_copies().unwrap().len()), (before + left, 0));
    }
    // Nor once the model is idle and another needs some of its room.
    run(&mut some, &slots, &input(4, &mut seed)).unwrap();
    some.experts_streamed = true;
    run(&mut some, &whole, &input(4, &mut seed)).unwrap();
    assert!(some.keeps_experts_in_ram());
    some.reclaim_idle_storage(1);
    assert!(!some.keeps_experts_in_ram());
}

/// Fails if the lack is only noticed when a step loads its weights as if it had what it asked for.
#[test]
fn experts_that_ram_has_no_room_for_are_not_taken_off_the_card() {
    let _cuda = CUDA_LIVE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(engine) = gpu("experts_that_ram_has_no_room_for_are_not_taken_off_the_card") else { return };
    let (store, mut seed) = (mixture(), 37);
    let whole = graph(&store, 1);
    let slots = whole.clone().with_expert_slots(SlotLayers::every(SLOTS)).unwrap();
    let mut be = backend(&engine, &store, true);
    let x = input(1, &mut seed);
    let want = run(&mut be, &whole, &x).unwrap();
    let budget = varena::global_pinned_host_budget();
    let limit = budget.limit_bytes();
    budget.set_limit_bytes(budget.used_bytes() + (1 << 20));
    let found = be.has_ram_for_experts(&whole.expert_layers());
    let refused = run(&mut be, &slots, &x);
    let again = run(&mut be, &whole, &x);
    budget.set_limit_bytes(limit);
    assert!(!found && !be.has_experts_in_ram(&whole.expert_layers()[0]));
    assert!(matches!(refused, Err(ExecError::OutOfPinnedRam { .. })), "{refused:?}");
    assert_eq!(again.unwrap(), want);
}

/// The machine's RAM and the run's limit can each refuse; the numbers are of the one that did.
#[test]
fn a_refusal_names_what_had_no_room() {
    let budget = varena::PinnedHostBudget::with_limit(40);
    let _held = budget.try_reserve(4).unwrap();
    let said = |bytes, left| refused_by(ShortAt::Experts, bytes, left, &budget);
    let of = |asked, free, limit| Shortage { asked: Some(asked), free: Some(free), reserved: Some(4), limit, ..Shortage::of(Memory::Ram, ShortAt::Experts) };
    assert_eq!(said(20, 18), of(20, 18, None), "other programs hold the machine's RAM");
    assert_eq!(said(20, -3), of(20, 0, None));
    assert_eq!(said(50, 60), of(50, 36, Some(40)));
}

#[test]
fn the_kernel_places_experts_by_the_same_rule_as_the_host() {
    let _cuda = CUDA_LIVE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(engine) = gpu("the_kernel_places_experts_by_the_same_rule_as_the_host") else { return };
    let cuda = engine.cuda_inner().unwrap();
    cuda.bind_thread_context().unwrap();
    let stream = cuda.compute_stream();
    let (slots, top_k, mut seed) = (26, 8, 17);
    let mut table = SlotTable::empty(slots, EXPERTS);
    let on_card = DeviceBuf::alloc_on_stream(cuda.driver_arc(), cuda.device(), table.to_bytes().len(), stream).unwrap();
    let ids_on_card = DeviceBuf::alloc_on_stream(cuda.driver_arc(), cuda.device(), 3 * EXPERTS * 4, stream).unwrap();
    on_card.upload_at_sync(0, &table.to_bytes(), stream).unwrap();
    let short = PinnedCounter::new(cuda.driver_arc()).unwrap();
    for step in 0..300 {
        let tokens = 1 + step % 3;
        let mut ids = vec![-1i32; 3 * EXPERTS];
        let mut picked = Vec::new();
        for token in 0..tokens {
            let mut row = Vec::new();
            while row.len() < top_k {
                let e = (noise(&mut seed) % EXPERTS as u64) as usize;
                if !row.contains(&e) {
                    row.push(e);
                }
            }
            for (k, &e) in row.iter().enumerate() {
                ids[token * EXPERTS + k] = e as i32;
                if !picked.contains(&e) {
                    picked.push(e);
                }
            }
        }
        let bytes: Vec<u8> = ids.iter().flat_map(|i| i.to_le_bytes()).collect();
        ids_on_card.upload_at_sync(0, &bytes, stream).unwrap();
        let (ids_ptr, table_ptr, all) = (ids_on_card.ptr(), on_card.ptr(), EXPERTS as i32);
        cuda.ops().moe_expert_assign(ids_ptr, table_ptr, &short, tokens as i32, top_k as i32, all, all, stream).unwrap();
        let copies = table.place(&picked);
        table.count_picks(tokens * top_k);

        let mut bytes = vec![0; table.to_bytes().len()];
        on_card.download_at_sync(0, &mut bytes, stream).unwrap();
        let word = |i: usize| i32::from_le_bytes(bytes[i * 4..][..4].try_into().unwrap());
        let want = table.to_bytes();
        // The header but for the planned copies, and the three lists that last.
        assert_eq!((&bytes[..8], &bytes[12..20]), (&want[..8], &want[12..20]), "step {step}");
        assert_eq!(bytes[HEADER * 4..][..3 * EXPERTS * 4], want[HEADER * 4..][..3 * EXPERTS * 4], "step {step}");
        let planned = (0..word(2) as usize).map(|i| HEADER + 3 * EXPERTS + i);
        let planned: Vec<_> = planned.map(|i| (word(i) as usize, word(i + EXPERTS) as usize)).collect();
        assert_eq!(planned, copies, "step {step}");
        let mut now = vec![0; 3 * EXPERTS * 4];
        ids_on_card.download_at_sync(0, &mut now, stream).unwrap();
        for token in 0..tokens {
            for k in 0..top_k {
                let i = token * EXPERTS + k;
                let slot = i32::from_le_bytes(now[i * 4..][..4].try_into().unwrap());
                assert_eq!(table.slot_of(ids[i] as usize), Some(slot as usize), "step {step}");
            }
        }
    }
    assert_eq!(short.get(), 0);
}

fn plan_copies(copies: usize, experts: usize) -> Vec<u8> {
    let mut words = vec![0i32; HEADER + 5 * experts];
    words[2] = copies as i32;
    for i in 0..copies {
        words[HEADER + 3 * experts + i] = i as i32;
        words[HEADER + 4 * experts + i] = i as i32;
    }
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// How fast the copy kernel reads Qwen4's experts over the bus, beside a plain copy.
#[test]
#[ignore = "a measurement"]
fn measure_the_copy_kernel() {
    let _cuda = CUDA_LIVE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let engine = gpu("measure_the_copy_kernel").expect("a GPU");
    let cuda = engine.cuda_inner().unwrap();
    cuda.bind_thread_context().unwrap();
    let (stream, experts, times) = (cuda.compute_stream(), 64usize, 40);
    for expert in [1_769_472usize, 2_041_200] {
        let host = PinnedHostBuf::alloc_zeroed(cuda.driver_arc(), expert * experts).unwrap();
        let card = |len| DeviceBuf::alloc_on_stream(cuda.driver_arc(), cuda.device(), len, stream).unwrap();
        let (slots, table) = (card(expert * experts), card(SlotTable::empty(experts, experts).to_bytes().len()));
        let timed = |what: String, bytes: usize, go: &dyn Fn()| {
            go();
            cuda.sync_compute_stream().unwrap();
            let start = Instant::now();
            (0..times).for_each(|_| go());
            cuda.sync_compute_stream().unwrap();
            let each = start.elapsed().as_secs_f64() / times as f64;
            println!("{expert} B an expert, {what}: {:.1} us, {:.1} GB/s", each * 1e6, bytes as f64 / each / 1e9);
        };
        let ids = card(experts * 4);
        ids.upload_at_sync(0, &(0..8i32).flat_map(|e| e.to_le_bytes()).collect::<Vec<_>>(), stream).unwrap();
        table.upload_at_sync(0, &SlotTable::empty(experts, experts).to_bytes(), stream).unwrap();
        let short = PinnedCounter::new(cuda.driver_arc()).unwrap();
        let (at, plan, all) = (ids.ptr(), table.ptr(), experts as i32);
        let assign = || cuda.ops().moe_expert_assign(at, plan, &short, 1, 8, all, all, stream).unwrap();
        timed("8 picked by the assign kernel".into(), 0, &assign);
        for copies in [0usize, 1, 2, 8, 51] {
            table.upload_at_sync(0, &plan_copies(copies, experts), stream).unwrap();
            for blocks in [32, 64, 128, 256, 512, 1024] {
                let (to, plan, all) = (slots.ptr(), table.ptr(), experts as i32);
                let fill = || cuda.ops().moe_expert_fill(&host, to, plan, expert as u64, all, blocks, stream).unwrap();
                timed(format!("{copies} copied by {blocks} blocks"), copies * expert, &fill);
            }
            let copy = || {
                for i in 0..copies {
                    slots.upload_at_from_pinned_async(i * expert, &host, i * expert, expert, stream).unwrap();
                }
            };
            timed(format!("{copies} copied by cuMemcpy"), copies * expert, &copy);
        }
    }
}

/// What the two kernels cost a token of 40 layers when every picked expert is there, in a captured graph.
#[test]
#[ignore = "a measurement"]
fn measure_a_token_with_nothing_to_copy() {
    let _cuda = CUDA_LIVE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let engine = gpu("measure_a_token_with_nothing_to_copy").expect("a GPU");
    let cuda = engine.cuda_inner().unwrap();
    cuda.bind_thread_context().unwrap();
    let (stream, experts, expert, layers, times) = (cuda.compute_stream(), 256usize, 4096usize, 40, 100);
    let host = PinnedHostBuf::alloc_zeroed(cuda.driver_arc(), expert * experts).unwrap();
    let short = PinnedCounter::new(cuda.driver_arc()).unwrap();
    let card = |len| DeviceBuf::alloc_on_stream(cuda.driver_arc(), cuda.device(), len, stream).unwrap();
    let (slots, ids) = (card(expert * experts), card(8 * 4));
    let mut graph = 0;
    for count in [26usize, 146, 242] {
        let empty = SlotTable::empty(count, experts).to_bytes();
        let tables: Vec<_> = (0..layers).map(|_| card(empty.len())).collect();
        for (assign, blocks) in [(true, None), (false, Some(256)), (true, Some(32)), (true, Some(256))] {
            // Expert 0 to 7 go to slot 0 to 7, so the ids stay as they are.
            ids.upload_at_sync(0, &(0..8i32).flat_map(|e| e.to_le_bytes()).collect::<Vec<_>>(), stream).unwrap();
            tables.iter().for_each(|t| t.upload_at_sync(0, &empty, stream).unwrap());
            let guard = cuda.begin_capture_segment(graph, false).unwrap_or_else(|_| panic!("no capture"));
            for table in &tables {
                let (n, all) = (expert as u64, experts as i32);
                if assign {
                    cuda.ops().moe_expert_assign(ids.ptr(), table.ptr(), &short, 1, 8, all, all, stream).unwrap();
                }
                if let Some(blocks) = blocks {
                    cuda.ops().moe_expert_fill(&host, slots.ptr(), table.ptr(), n, all, blocks, stream).unwrap();
                }
            }
            cuda.end_and_launch_capture_segment(graph, guard).unwrap_or_else(|_| panic!("no graph"));
            cuda.sync_compute_stream().unwrap();
            let start = Instant::now();
            for _ in 0..times {
                cuda.launch_graph(graph).unwrap();
                cuda.sync_compute_stream().unwrap();
            }
            let each = start.elapsed().as_secs_f64() * 1e6 / times as f64;
            println!("{count} slots, assign {assign}, fill by {blocks:?} blocks: {each:.0} us a token, {:.1} a layer", each / layers as f64);
            graph += 1;
        }
    }
}

/// A captured graph runs while part of the slots' address range has no memory behind it, and
/// goes on to use that part once it has: the slots can grow and shrink without capturing again.
#[test]
#[ignore = "a measurement"]
fn a_captured_graph_outlives_a_change_of_the_slots() {
    let _cuda = CUDA_LIVE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let engine = gpu("a_captured_graph_outlives_a_change_of_the_slots").expect("a GPU");
    let cuda = engine.cuda_inner().unwrap();
    cuda.bind_thread_context().unwrap();
    let (stream, experts, expert) = (cuda.compute_stream(), 64usize, 2usize << 20);
    let mut host = PinnedHostBuf::alloc_zeroed(cuda.driver_arc(), expert * experts).unwrap();
    for (i, bytes) in host.as_mut_slice().chunks_exact_mut(expert).enumerate() {
        bytes.fill(i as u8 + 1);
    }
    let whole = expert * experts;
    let slots = varena::GpuMemoryManager::open(cuda.device()).unwrap().scratch_arena_on_stream(whole, 0).unwrap();
    let card = |len| DeviceBuf::alloc_on_stream(cuda.driver_arc(), cuda.device(), len, stream).unwrap();
    let (table, ids) = (card(SlotTable::empty(8, experts).to_bytes().len()), card(experts * 4));
    let step = |first: usize| {
        let picked: Vec<u8> = (0..8).flat_map(|k| ((first + k) as i32 % 64).to_le_bytes()).collect();
        ids.upload_at_sync(0, &picked, stream).unwrap();
    };
    let holds = |first: usize, slots_now: usize| {
        cuda.sync_compute_stream().unwrap();
        let mut bytes = vec![0; SlotTable::empty(8, experts).to_bytes().len()];
        table.download_at_sync(0, &mut bytes, stream).unwrap();
        let now = SlotTable::from_bytes(&bytes, experts);
        let out = card(expert);
        for k in 0..8 {
            let e = (first + k) % 64;
            let slot = now.slot_of(e).expect("a slot");
            assert!(slot < slots_now);
            cuda.dtod_async(out.ptr(), slots.ptr() + (slot * expert) as u64, expert).unwrap();
            let mut got = vec![0; expert];
            out.download_at_sync(0, &mut got, stream).unwrap();
            assert!(got.iter().all(|&b| b == e as u8 + 1), "expert {e} in slot {slot}");
        }
    };
    let resize = |to: usize| {
        cuda.sync_compute_stream().unwrap();
        slots.unmap_physical().unwrap();
        assert!(slots.ensure_mapped(to * expert).unwrap());
        table.upload_at_sync(0, &SlotTable::empty(to, experts).to_bytes(), stream).unwrap();
        println!("{to} slots: {} of {} bytes have memory", slots.mapped_bytes(), slots.reserved_bytes());
    };

    let short = PinnedCounter::new(cuda.driver_arc()).unwrap();
    resize(8);
    step(0);
    let guard = cuda.begin_capture_segment(0, false).unwrap_or_else(|_| panic!("no capture"));
    cuda.ops().moe_expert_assign(ids.ptr(), table.ptr(), &short, 1, 8, 64, 64, stream).unwrap();
    cuda.ops().moe_expert_fill(&host, slots.ptr(), table.ptr(), expert as u64, 64, COPY_BLOCKS, stream).unwrap();
    cuda.end_and_launch_capture_segment(0, guard).unwrap_or_else(|_| panic!("no graph"));
    holds(0, 8);
    for to in [16, 64, 24, 8] {
        resize(to);
        for i in 0..20 {
            step(i * 5);
            cuda.launch_graph(0).unwrap();
            holds(i * 5, to);
        }
    }
}
