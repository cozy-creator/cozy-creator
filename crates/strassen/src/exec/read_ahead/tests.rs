use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use super::*;
use crate::exec::dma_stage::{DmaRing, PinnedDmaConfig};
use crate::exec::executor::ExecError;
use crate::exec::graph::{BlockId, GraphBuilder, OpGraph, OpKind, PrecisionReq, TensorDesc, WeightEncoding};
use crate::exec::kernels::{ExecTarget, select_kernels_for_graph};
use crate::exec::planner::{CompiledPlan, HardwareBudget, ScheduleOp, allocate_arena, plan_residency_ladder};
use crate::DType;

const PIECE: usize = 4096;
const COMPUTE: usize = 0;
const COPIES: usize = 1;

/// A card as CUDA's streams make it: each does its work in order, and a wait is for what the event recorded last *when the wait was put
/// there*. If that is done, or if it never recorded anything, the wait is over at once.
#[derive(Clone, Default)]
struct Card(Arc<Mutex<Streams>>);

#[derive(Default)]
struct Streams {
    work: [VecDeque<Work>; 2],
    /// This one does its work as soon as nothing holds it up, the other as late as it may. `None`: both are late.
    eager: Option<usize>,
    records: usize,
    done: BTreeSet<usize>,
    events: BTreeMap<u32, usize>,
    memory: Vec<Vec<u8>>,
    /// Blocks that computed with other bytes than theirs.
    wrong: usize,
    computed: usize,
}

enum Work {
    Record(usize),
    Wait(usize),
    Copy { from: Arc<Mutex<Option<Slot>>>, offset: usize, to: Place, len: usize },
    Compute { from: Place, right: Arc<Vec<u8>> },
}

type Place = (usize, usize);

struct Slot(Vec<u8>, #[expect(dead_code, reason = "counts the piece")] varena::PinnedHostReservation);

impl AsMut<[u8]> for Slot {
    fn as_mut(&mut self) -> &mut [u8] {
        &mut self.0
    }
}

impl Streams {
    fn put(&mut self, stream: usize, work: Work) {
        self.work[stream].push_back(work);
        if let Some(eager) = self.eager {
            while self.step(eager) {}
        }
    }

    fn step(&mut self, stream: usize) -> bool {
        if let Some(Work::Wait(record)) = self.work[stream].front()
            && !self.done.contains(record)
        {
            return false;
        }
        match self.work[stream].pop_front() {
            None => return false,
            Some(Work::Wait(_)) => {}
            Some(Work::Record(record)) => {
                self.done.insert(record);
            }
            Some(Work::Copy { from, offset, to: (memory, at), len }) => {
                let from = from.lock().unwrap();
                let from = from.as_ref().expect("a piece was used again before its copy was done");
                self.memory[memory][at..][..len].copy_from_slice(&from.0[offset..][..len]);
            }
            Some(Work::Compute { from: (memory, at), right }) => {
                self.computed += 1;
                self.wrong += usize::from(self.memory[memory][at..][..right.len()] != right[..]);
            }
        }
        true
    }

    fn record(&mut self, stream: usize) -> usize {
        self.records += 1;
        self.put(stream, Work::Record(self.records));
        self.records
    }

    fn finish(&mut self, record: usize) {
        let first = self.eager.unwrap_or(COMPUTE);
        while !self.done.contains(&record) {
            assert!(self.step(first) || self.step(1 - first), "both streams wait for good");
        }
    }
}

impl Card {
    fn new(memory: &[usize], eager: Option<usize>) -> Self {
        let memory = memory.iter().map(|&bytes| vec![0; bytes]).collect();
        Self(Arc::new(Mutex::new(Streams { memory, eager, ..Default::default() })))
    }

    fn signal(&self, stream: usize, event: u32) {
        let mut card = self.0.lock().unwrap();
        let record = card.record(stream);
        card.events.insert(event, record);
    }

    fn wait(&self, stream: usize, event: u32) {
        let mut card = self.0.lock().unwrap();
        if let Some(&record) = card.events.get(&event) {
            card.put(stream, Work::Wait(record));
        }
    }

    fn join(&self) {
        let mut card = self.0.lock().unwrap();
        for stream in [COPIES, COMPUTE] {
            let record = card.record(stream);
            card.finish(record);
        }
    }
}

impl DmaRingBackend for Card {
    type Dst = usize;
    type Stream = usize;
    type Slot = Slot;
    type Transfer = (Arc<Mutex<Option<Slot>>>, usize);

    fn alloc_slot(&self, bytes: usize, budget: &Arc<varena::PinnedHostBudget>) -> Result<Option<Slot>, ExecError> {
        Ok(budget.try_reserve(bytes).map(|held| Slot(vec![0; bytes], held)))
    }
    fn launch(&self, slot: Slot, parts: &[CopyPart<usize>], stream: usize) -> Result<Self::Transfer, ExecError> {
        let slot = Arc::new(Mutex::new(Some(slot)));
        let mut card = self.0.lock().unwrap();
        for part in parts {
            card.put(stream, Work::Copy { from: Arc::clone(&slot), offset: part.offset, to: (part.dst, part.dst_offset), len: part.len });
        }
        Ok((slot, card.record(stream)))
    }
    fn is_done(&self, (_, record): &Self::Transfer) -> bool {
        self.0.lock().unwrap().done.contains(record)
    }
    fn wait_on(&self, (_, record): &Self::Transfer, stream: usize) -> Result<(), ExecError> {
        self.0.lock().unwrap().put(stream, Work::Wait(*record));
        Ok(())
    }
    fn wait_reclaim(&self, (slot, record): Self::Transfer) -> Result<Slot, ExecError> {
        self.0.lock().unwrap().finish(record);
        Ok(slot.lock().unwrap().take().unwrap())
    }
    fn copy_pageable(&self, dst: &usize, off: usize, data: &[u8], _: usize) -> Result<(), ExecError> {
        self.join();
        self.0.lock().unwrap().memory[*dst][off..][..data.len()].copy_from_slice(data);
        Ok(())
    }
}

/// Bytes that count how often they are read.
struct Bytes {
    bytes: Arc<Vec<u8>>,
    reads: AtomicUsize,
}

impl AsRef<[u8]> for Bytes {
    fn as_ref(&self) -> &[u8] {
        self.reads.fetch_add(1, Ordering::SeqCst);
        &self.bytes
    }
}

type Weights = Arc<BTreeMap<String, Arc<Bytes>>>;

fn weights(lens: impl IntoIterator<Item = usize>) -> (Vec<WeightRef>, Weights) {
    let mut refs = Vec::new();
    let all = lens.into_iter().enumerate().map(|(nth, len)| {
        let key = format!("w{nth}");
        refs.push(WeightRef::new("model", &key, len as u64, WeightEncoding::F32));
        let bytes = Arc::new((0..len).map(|i| ((i * 7 + nth * 31) % 251) as u8 + 1).collect());
        (key, Arc::new(Bytes { bytes, reads: AtomicUsize::new(0) }))
    });
    let all = all.collect();
    (refs, Arc::new(all))
}

fn source(weights: &Weights, weight: &WeightRef) -> UploadSource {
    UploadSource::Bytes(Arc::clone(&weights[&weight.key]) as _, 0)
}

fn reads_of(weights: &Weights) -> ReadsOf {
    let weights = Arc::clone(weights);
    Box::new(move |block| block.iter().map(|w| Read { src: source(&weights, w), len: w.bytes as usize, ends: false }).collect())
}

fn ring(card: &Card, pieces: usize) -> (DmaRing<Card>, Arc<varena::PinnedHostBudget>) {
    let budget = varena::PinnedHostBudget::with_limit(pieces * PIECE);
    let config = PinnedDmaConfig { slot_bytes: PIECE, max_total_bytes: pieces * PIECE };
    (DmaRing::with_backend(card.clone(), COPIES, Arc::clone(&budget), config), budget)
}

fn queue_block(ring: &mut DmaRing<Card>, dst: usize, block: &[WeightRef], weights: &Weights) -> Result<Vec<usize>, ExecError> {
    ring.load_block(block, |ring| {
        let mut at = 0;
        block.iter().map(|w| {
            let begins = at;
            ring.queue(&dst, at, &source(weights, w), w.bytes as usize)?;
            at += w.bytes as usize;
            Ok(begins)
        }).collect()
    })
}

/// Eight blocks of two layers.
fn blocks() -> (OpGraph, Weights) {
    let (refs, all) = weights([16 * 16 * 4; 16]);
    let mut gb = GraphBuilder::new();
    let mut cur = gb.input("x", TensorDesc::contiguous(vec![2, 16], DType::F32));
    for (at, pair) in refs.chunks(2).enumerate() {
        let block = gb.block_enter(format!("blk_{at}"));
        for (nth, w) in pair.iter().enumerate() {
            cur = gb.linear(format!("lin_{at}_{nth}"), cur, 16, 16, w.clone(), None, PrecisionReq::strict_f32());
        }
        gb.block_exit(block);
    }
    gb.mark_output(cur);
    (gb.finish().unwrap(), all)
}

fn plan(graph: &OpGraph, slots: usize) -> CompiledPlan {
    let choices = select_kernels_for_graph(graph, ExecTarget::CpuRef).unwrap();
    let arena = allocate_arena(graph, &choices).unwrap();
    // A block takes a page of 2 MiB.
    let budget = HardwareBudget { usable_vram_bytes: arena.vmm_window_bytes + (slots as u64) * (2 << 20), vram_cap_bytes: None, steps: 4 };
    let ladder = plan_residency_ladder(graph, &arena, &budget).unwrap();
    ladder.primary().unwrap().clone()
}

/// Runs the plan's schedule as the executor does. Returns how many layers computed, and how many of them with wrong weights.
fn run(graph: &OpGraph, weights: &Weights, slots: usize, pieces: usize, eager: Option<usize>, schedule: impl Fn(&CompiledPlan) -> Vec<ScheduleOp>) -> (usize, usize) {
    let plan = plan(graph, slots);
    let schedule = schedule(&plan);
    let card = Card::new(&[8192; 8], eager);
    let (mut ring, _) = ring(&card, pieces);
    let round: Vec<_> = plan.schedule.iter().filter_map(|op| match op {
        ScheduleOp::WeightH2D { weights, .. } => Some(weights.clone()),
        _ => None,
    }).collect();
    assert_eq!((plan.ring_slots, round.len()), (slots.min(2), if slots > 2 { 10 - slots } else { 8 }));
    for _step in 0..3 {
        ring.follow(round.iter(), || (reads_of(weights), Vec::new())).unwrap();
        let mut places = BTreeMap::new();
        for op in &schedule {
            match op {
                ScheduleOp::WeightH2D { slot, weights: block, .. } => {
                    let at = queue_block(&mut ring, slot.slot.0 as usize % 8, block, weights).unwrap();
                    places.extend(block.iter().zip(at).map(|(w, at)| (w.key.clone(), (slot.slot.0 as usize % 8, at))));
                }
                ScheduleOp::SignalCopyReady { event, .. } => card.signal(COPIES, event.0),
                ScheduleOp::WaitCopyReady { event, .. } => card.wait(COMPUTE, event.0),
                ScheduleOp::SignalCopyFree { event, .. } => card.signal(COMPUTE, event.0),
                ScheduleOp::WaitCopyFree { event, .. } => card.wait(COPIES, event.0),
                ScheduleOp::ComputeNode { node_id, weight_slot: Some(slot), .. } => {
                    for w in graph.node(*node_id).unwrap().op.weight_refs() {
                        // Late copies haven't said yet where the weights lie, but they do lie one behind the other.
                        let nth = w.key[1..].parse::<usize>().unwrap() % 2;
                        let place = places.get(&w.key).copied().unwrap_or((slot.slot.0 as usize % 8, nth * w.bytes as usize));
                        card.0.lock().unwrap().put(COMPUTE, Work::Compute { from: place, right: Arc::clone(&weights[&w.key].bytes) });
                    }
                }
                ScheduleOp::TerminalJoin { .. } => card.join(),
                _ => {}
            }
        }
        card.join();
    }
    ring.drain().unwrap();
    let card = card.0.lock().unwrap();
    (card.computed, card.wrong)
}

const EAGER: [Option<usize>; 3] = [None, Some(COMPUTE), Some(COPIES)];

#[test]
fn each_block_computes_with_its_own_weights_whichever_stream_is_ahead() {
    let (graph, weights) = blocks();
    // One slot, two, and two beside blocks that stay. A ring with less than a block in it, with more, and with more than a round.
    for (slots, streamed) in [(1, 8), (2, 8), (5, 5)] {
        for pieces in [1, 2, 3, 40] {
            for eager in EAGER {
                let ran = run(&graph, &weights, slots, pieces, eager, |plan| plan.schedule.clone());
                assert_eq!(ran, (3 * 2 * streamed, 0), "{slots} slots, {pieces} pieces, {eager:?}");
            }
        }
    }
}

/// What a second thread for copies could do: a block is launched before its copy is, and with it the wait before the record.
/// So the test above would tell, whether the ring returned before its copies have started or the order of the plan was wrong.
#[test]
fn the_card_of_these_tests_tells_when_a_wait_is_issued_before_its_record() {
    let (graph, weights) = blocks();
    let late = |plan: &CompiledPlan| {
        let mut schedule: Vec<ScheduleOp> = Vec::new();
        let mut held: Vec<(BlockId, ScheduleOp)> = Vec::new();
        let mut ops = plan.schedule.iter().cloned();
        while let Some(op) = ops.next() {
            if let ScheduleOp::WeightH2D { block: Some(block), .. } = &op {
                let block = *block;
                held.push((block, op));
                held.push((block, ops.next().expect("its record")));
                continue;
            }
            let ends = match &op {
                ScheduleOp::ComputeNode { node_id, .. } => match graph.node(*node_id).unwrap().op {
                    OpKind::BlockExit(block) => Some(block),
                    _ => None,
                },
                _ => None,
            };
            schedule.push(op);
            if let Some(ends) = ends {
                let (now, later) = std::mem::take(&mut held).into_iter().partition(|(block, _)| *block == ends);
                held = later;
                schedule.extend(Vec::into_iter(now).map(|(_, op)| op));
            }
        }
        schedule
    };
    let wrong: Vec<_> = EAGER.into_iter().map(|eager| run(&graph, &weights, 2, 40, eager, late).1).collect();
    assert!(wrong[1] > 0, "the card computed before the weights were there, and nobody noticed: {wrong:?}");
}

fn until(what: impl Fn() -> bool) {
    let begun = std::time::Instant::now();
    while !what() {
        assert!(begun.elapsed().as_secs() < 20, "it never happened");
        std::thread::yield_now();
    }
}

#[test]
fn blocks_are_read_before_they_are_asked_for_and_once_a_round() {
    let (refs, weights) = weights([PIECE; 6]);
    let round: Vec<_> = refs.chunks(1).map(<[_]>::to_vec).collect();
    let reads = |nth: usize| weights[&format!("w{nth}")].reads.load(Ordering::SeqCst);
    let card = Card::new(&[PIECE], Some(COPIES));
    let (mut ring, _) = ring(&card, 3);
    ring.follow(round.iter(), || (reads_of(&weights), Vec::new())).unwrap();
    for step in 1..=4 {
        for (nth, block) in round.iter().enumerate() {
            // This block and the two behind it, over the end of the step too.
            for ahead in nth..nth + 3 {
                until(|| reads(ahead % 6) == step + ahead / 6);
            }
            assert_eq!(reads((nth + 3) % 6), step - 1 + (nth + 3) / 6, "only as far as there are pieces");
            queue_block(&mut ring, 0, block, &weights).unwrap();
            card.join();
            assert!(card.0.lock().unwrap().memory[0] == **weights[&block[0].key].bytes);
        }
        // The same round goes on.
        ring.follow(round.iter(), || (reads_of(&weights), Vec::new())).unwrap();
    }
}

/// Everything that may come between, in any order: blocks passed over, weights that aren't in the round or no longer the same, other loads,
/// another round, more and fewer pieces, a cancelled load.
#[test]
fn whatever_comes_between_the_right_bytes_arrive_and_no_piece_is_lost() {
    let mut seed = 7u64;
    let mut any = |below: usize| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as usize % below
    };
    for _ in 0..60 {
        let (refs, all) = weights((0..12).map(|_| 1 + any(3 * PIECE)));
        let other = weights(refs.iter().map(|w| w.bytes as usize)).1;
        let card = Card::new(&[16 * PIECE, 4 * PIECE], EAGER[any(3)]);
        let budget = varena::PinnedHostBudget::with_limit((1 + any(12)) * PIECE);
        let usual = 1 + any(4);
        let config = PinnedDmaConfig { slot_bytes: PIECE, max_total_bytes: usual * PIECE };
        let mut ring = DmaRing::with_backend(card.clone(), COPIES, Arc::clone(&budget), config);
        let mut round: Vec<Vec<WeightRef>> = Vec::new();
        for _ in 0..80 {
            match any(12) {
                0 => {
                    round = refs.chunks(1 + any(4)).map(<[_]>::to_vec).collect();
                    let (left_out, ends, from) = (any(4), any(3), Arc::clone(&all));
                    let reads_of = move |block: &[WeightRef]| {
                        let read = |(nth, w): (usize, &WeightRef)| Read { src: source(&from, w), len: w.bytes as usize, ends: nth % 3 == ends };
                        block.iter().enumerate().filter(|(nth, _)| nth % 4 != left_out).map(read).collect()
                    };
                    ring.follow(round.iter(), || (Box::new(reads_of), Vec::new())).unwrap();
                }
                1 => ring.resize(any(20) * PIECE).unwrap(),
                2 => assert!(ring.rest().unwrap() <= 20 * PIECE),
                3 => {
                    let w = &refs[any(12)];
                    ring.load(|ring| ring.queue(&1, 0, &source(&all, w), w.bytes as usize)).unwrap();
                    card.join();
                    assert!(card.0.lock().unwrap().memory[1][..w.bytes as usize] == all[&w.key].bytes[..]);
                }
                4 if !round.is_empty() => {
                    let stop = Arc::new(AtomicBool::new(false));
                    let block = round[any(round.len())].clone();
                    let stopped = crate::exec::cancel::with_request_cancellation(Arc::clone(&stop), || {
                        ring.load_block(&block, |ring| {
                            ring.queue(&0, 0, &source(&all, &block[0]), block[0].bytes as usize)?;
                            stop.store(true, Ordering::Release);
                            ring.queue(&0, 0, &source(&all, &block[0]), 1)
                        })
                    });
                    assert!(matches!(stopped, Err(ExecError::Cancelled)));
                }
                _ if !round.is_empty() => {
                    // Mostly the next one.
                    let first = any(round.len());
                    for nth in first..first + any(5) {
                        let block = round[nth % round.len()].clone();
                        let from = if any(6) == 0 { &other } else { &all };
                        let merges = any(4);
                        let mut at = Vec::new();
                        ring.load_block(&block, |ring| {
                            let mut end = 0;
                            for w in &block {
                                ring.queue(&0, end, &source(from, w), w.bytes as usize)?;
                                at.push(end);
                                end += w.bytes as usize;
                                // A LoRA's merge finds the whole weight, whether it waits in the ring or is launched at once.
                                let merge = {
                                    let (card, right, from) = (card.clone(), Arc::clone(&from[&w.key].bytes), (0, end - w.bytes as usize));
                                    move || card.0.lock().unwrap().put(COPIES, Work::Compute { from, right })
                                };
                                match merges {
                                    0 => ring.then(Box::new(move || Ok(merge())))?,
                                    1 => {
                                        ring.start_queued()?;
                                        merge();
                                    }
                                    _ => {}
                                }
                            }
                            Ok(())
                        })
                        .unwrap();
                        card.join();
                        for (w, at) in block.iter().zip(at) {
                            assert!(card.0.lock().unwrap().memory[0][at..][..w.bytes as usize] == from[&w.key].bytes[..], "{}", w.key);
                        }
                    }
                }
                _ => {}
            }
        }
        assert_eq!(card.0.lock().unwrap().wrong, 0, "a merge found another weight than its own");
        // Every piece comes back, so the ring gets by with the usual ones again.
        ring.rest().unwrap();
        assert!(ring.bytes() <= usual * PIECE);
        assert_eq!(budget.used_bytes(), ring.bytes());
        drop(ring);
        assert_eq!(budget.used_bytes(), 0);
    }
}

#[test]
fn what_can_not_be_read_ends_the_load_that_asks_for_it() {
    use std::io::Write;
    let mut file = tempfile::tempfile().unwrap();
    file.write_all(&[5; PIECE + 9]).unwrap();
    let file = Arc::new(file);
    let (refs, _) = weights([PIECE, PIECE]);
    let round = vec![vec![refs[0].clone()], vec![refs[1].clone()]];
    let place = move |w: &WeightRef| UploadSource::File(Arc::clone(&file), if w.key == "w0" { 0 } else { PIECE as u64 });
    let card = Card::new(&[PIECE], None);
    let (mut ring, _) = ring(&card, 4);
    let ahead = place.clone();
    ring.follow(round.iter(), || (Box::new(move |block| block.iter().map(|w| Read { src: ahead(w), len: PIECE, ends: false }).collect()), Vec::new())).unwrap();
    let mut load = |nth: usize| ring.load_block(&round[nth], |ring| ring.queue(&0, 0, &place(&round[nth][0]), PIECE));
    load(0).unwrap();
    assert!(matches!(load(1), Err(ExecError::Backend { context, .. }) if context == "dma_ring_read"));
    // The next run begins anew.
    load(0).unwrap();
    card.join();
    assert!(card.0.lock().unwrap().memory[0] == [5; PIECE]);
}

#[test]
fn only_what_the_ram_can_not_hold_is_read_far_ahead() {
    use crate::exec::dma_stage::{MAX_PINNED_DMA_STAGE_BYTES as USUAL, reach};
    const GB: u64 = 1_000_000_000;
    assert_eq!(reach(19 * GB, 21 * GB, 0), USUAL);
    assert_eq!(reach(300 * GB, 44 * GB, 0), 5_500_000_000);
    assert_eq!(reach(19 * GB, 0, 0), USUAL);
    // Merged copies have taken the RAM meanwhile. The next plan reads as far ahead.
    assert_eq!((reach(20 * GB, 10 * GB, 0), reach(12 * GB, 2 * GB, 8 * GB)), (1_250_000_000, 1_250_000_000));
}

#[test]
fn what_stays_in_ram_is_spread_over_the_round() {
    // MAGI-2's Preview: a layer of 0.27 GB, then twelve heads' experts.
    let sizes: Vec<u64> = (0..36).flat_map(|_| std::iter::once(270).chain([252; 12])).collect();
    let all: u64 = sizes.iter().sum();
    let layers = |stay: &[bool]| -> Vec<u64> { stay.chunks(13).zip(sizes.chunks(13)).map(|(stay, sizes)| stay.iter().zip(sizes).map(|(stays, size)| size * u64::from(*stays)).sum()).collect() };
    for part in [3, 5, 7] {
        let room = all * part / 10;
        let stay = stay_in_ram(&sizes, room);
        let of_layers = layers(&stay);
        let kept: u64 = of_layers.iter().sum();
        assert!(kept <= room && kept + 270 > room);
        let even = room / 36;
        assert!(of_layers.iter().all(|kept| kept.abs_diff(even) <= 2 * 270), "{even}: {of_layers:?}");
        // A little less room: some leave, no others come.
        let less = stay_in_ram(&sizes, room - room / 150);
        assert!(less.iter().zip(&stay).all(|(less, more)| !less || *more) && less != stay);
    }
    assert_eq!((stay_in_ram(&sizes, 0), stay_in_ram(&sizes, all)), (vec![false; sizes.len()], vec![true; sizes.len()]));
}

/// What isn't to stay leaves the page cache once it's read, and only that.
#[cfg(target_os = "linux")]
#[test]
fn a_block_that_is_not_to_stay_leaves_the_page_cache() {
    use std::io::Write;
    const BLOCK: usize = 1 << 20;
    let mut file = tempfile::tempfile().unwrap();
    file.write_all(&vec![5; 4 * BLOCK]).unwrap();
    // What was just written lies there in larger pieces than a block, which only leave whole. So it's read from the disk here, as models are.
    file.sync_all().unwrap();
    platform::durable::wont_need(&file, 0, 4 * BLOCK as u64);
    let in_ram = platform::durable::cached_pages(&file, 0, 4 * BLOCK as u64).is_none_or(|(held, _)| held > 0);
    let file = Arc::new(file);
    let (refs, _) = weights([BLOCK; 4]);
    let round: Vec<_> = refs.chunks(1).map(<[_]>::to_vec).collect();
    let card = Card::new(&[BLOCK], None);
    let config = PinnedDmaConfig { slot_bytes: BLOCK, max_total_bytes: 2 * BLOCK };
    let mut ring = DmaRing::with_backend(card.clone(), COPIES, varena::PinnedHostBudget::with_limit(2 * BLOCK), config);
    let place = { let (file, refs) = (Arc::clone(&file), refs.clone()); move |w: &WeightRef| UploadSource::File(Arc::clone(&file), (refs.iter().position(|of| of == w).unwrap() * BLOCK) as u64) };
    let ahead = place.clone();
    ring.follow(round.iter(), || (Box::new(move |block| block.iter().map(|w| Read { src: ahead(w), len: BLOCK, ends: false }).collect()), vec![true, false, true, false])).unwrap();
    let held = [false, true].map(|comes_again| {
        // The first step drops nothing: it may be the only one.
        for _ in 0..1 + usize::from(comes_again) {
            if comes_again {
                ring.follow(round.iter(), || unreachable!()).unwrap();
            }
            for block in &round {
                ring.load_block(block, |ring| ring.queue(&0, 0, &place(&block[0]), BLOCK)).unwrap();
            }
        }
        card.join();
        [0, 1, 2, 3].map(|block| platform::durable::cached_pages(&file, (block * BLOCK) as u64, BLOCK as u64))
    });
    ring.rest().unwrap();
    // A temporary folder that lies in RAM keeps everything.
    if let (false, [first, [Some((a, of)), Some((b, _)), Some((c, _)), Some((d, _))]]) = (in_ram, held) {
        assert!(first.iter().all(|held| *held == Some((of, of))), "{first:?}");
        // The piece read ahead last may have come back meanwhile.
        assert!((a, c) == (of, of) && (b + d) * 4 <= 5 * of, "{held:?}");
        eprintln!("looked at the page cache: {held:?}");
    }
}

/// A moment without RAM costs one step, and a larger ring makes way for whoever can't do without.
#[test]
fn the_ring_grows_again_and_makes_way() {
    let (refs, weights) = weights([PIECE; 8]);
    let round: Vec<_> = refs.chunks(1).map(<[_]>::to_vec).collect();
    let card = Card::new(&[PIECE], Some(COPIES));
    let budget = varena::PinnedHostBudget::with_limit(8 * PIECE);
    let config = PinnedDmaConfig { slot_bytes: PIECE, max_total_bytes: 3 * PIECE };
    let mut ring = DmaRing::with_backend(card.clone(), COPIES, Arc::clone(&budget), config);
    let others = budget.try_reserve(7 * PIECE).unwrap();
    let step = |ring: &mut DmaRing<Card>| {
        ring.follow(round.iter(), || (reads_of(&weights), Vec::new())).unwrap();
        for block in &round {
            queue_block(ring, 0, block, &weights).unwrap();
        }
        card.join();
        ring.bytes() / PIECE
    };
    assert_eq!(step(&mut ring), 1);
    drop(others);
    assert_eq!(step(&mut ring), 3);
    ring.resize(6 * PIECE).unwrap();
    assert_eq!(step(&mut ring), 6);
    ring.makes_way().unwrap();
    assert_eq!((ring.bytes(), budget.used_bytes()), (3 * PIECE, 3 * PIECE));
    assert_eq!(step(&mut ring), 3);
}
