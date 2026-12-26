//! Signs that an engine's work goes on, for whoever would otherwise take minutes of computing for a hang.
//!
//! Work is only put on the card's queue here, so being done with that says nothing. A sign is a mark among the kernels, which a recorded
//! graph keeps: the card itself sets it in page-locked memory once it has got there, and never if it has failed. No thread of the
//! computer's is needed for that, so a busy computer doesn't hold up the card.
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use super::graph::{NodeId, OpGraph, OpKind, OpNode};
use super::planner::ScheduleOp;
#[cfg(feature = "cuda")]
use crate::cuda_ffi::{CudaDriver, PinnedCounter, StreamHandle};

/// How much is computed from one sign to the next, in multiplications and additions: a few tenths of a second on a fast card and about
/// twenty on the slowest. Every graph counts from its start, so between two of them it can be twice as much.
pub(crate) const WORK_PER_SIGN: u64 = 20_000_000_000_000;
/// What reading a byte of weights and sending it to the card counts as: 2 GB make a sign, twenty seconds of a hard disk.
const WORK_PER_BYTE: u64 = WORK_PER_SIGN / 2_000_000_000;

/// How often who waits looks for new ones.
pub const LOOK_EVERY: Duration = Duration::from_secs(1);

/// Where a graph gives its signs.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignPlan {
    /// The ends of blocks behind which there is one.
    pub(crate) after: Vec<NodeId>,
    /// The work behind the last of them.
    pub(crate) rest: u64,
}

impl SignPlan {
    pub(crate) fn of(graph: &OpGraph, schedule: &[ScheduleOp]) -> Self {
        let mut plan = Self::default();
        for op in schedule {
            match op {
                ScheduleOp::WeightH2D { bytes, .. } => plan.rest = plan.rest.saturating_add(bytes.saturating_mul(WORK_PER_BYTE)),
                ScheduleOp::ComputeNode { node_id, .. } => {
                    let Some(node) = graph.node(*node_id) else { continue };
                    plan.rest = plan.rest.saturating_add(work(graph, node));
                    if matches!(node.op, OpKind::BlockExit(_)) && plan.rest >= WORK_PER_SIGN {
                        plan.after.push(node.id);
                        plan.rest = 0;
                    }
                }
                _ => {}
            }
        }
        plan
    }

    /// The work since the last sign once this graph has run too, given what it was before.
    pub(crate) fn since(&self, before: u64) -> u64 {
        if self.after.is_empty() { before.saturating_add(self.rest) } else { self.rest }
    }
}

/// What `node` computes, roughly: only what can make a run long.
fn work(graph: &OpGraph, node: &OpNode) -> u64 {
    let shape = |at: usize| node.inputs.get(at).and_then(|&val| graph.value_desc(val)).map_or(&[][..], |desc| &desc.shape);
    let count = |shape: &[usize]| shape.iter().fold(1u64, |n, &d| n.saturating_mul(d as u64));
    let out = || node.outputs.first().and_then(|&val| graph.value_desc(val)).map_or(0, |desc| count(&desc.shape));
    let times = |a: u64, b: usize| a.saturating_mul(b as u64);
    match &node.op {
        OpKind::Linear { out_features, .. } | OpKind::SwiGluLinear { out_features, .. } => times(count(shape(0)), 2 * out_features),
        OpKind::Moe { top_k, shared, hidden, .. } => times(count(shape(0)), 6 * hidden * (top_k + shared)),
        OpKind::Attention(params) | OpKind::MaskedAttention { params, .. } => {
            let (q, k) = (shape(0), shape(1));
            let batch = if k.len() > 3 { k[0] } else { 1 };
            let keys = count(k) / times(batch as u64, params.kv_heads * params.head_dim).max(1);
            count(q).saturating_mul(4).saturating_mul(keys)
        }
        OpKind::Conv2d { in_channels, groups, kernel, .. } => {
            times(out(), 2 * in_channels / (*groups).max(1) * kernel.iter().product::<usize>())
        }
        OpKind::Conv3d { in_channels, groups, kernel, .. } => {
            times(out(), 2 * in_channels / (*groups).max(1) * kernel.iter().product::<usize>())
        }
        _ => 0,
    }
}

/// From when on a person is told that an FFmpeg is only busy.
pub const SAY_BUSY_AFTER: Duration = platform::liveness::DEFAULT_BUSY_WITHOUT_PROGRESS_AFTER;

/// What a run that is waited for says of itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Life {
    GetsOn,
    /// Its FFmpeg is busy, and nothing has got on for so long.
    Busy(Duration),
}

/// An engine's signs.
#[derive(Default)]
pub struct Signs {
    given: AtomicU64,
    /// Set by the card. Marks since the last look count as one sign.
    #[cfg(feature = "cuda")]
    mark: Option<PinnedCounter>,
}

impl std::fmt::Debug for Signs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Signs").field(&self.given).finish()
    }
}

impl Signs {
    /// How many there have been.
    pub fn given(&self) -> u64 {
        #[cfg(feature = "cuda")]
        if self.mark.as_ref().is_some_and(PinnedCounter::take) {
            self.give();
        }
        self.given.load(Ordering::Acquire)
    }

    pub(crate) fn give(&self) {
        self.given.fetch_add(1, Ordering::Release);
    }

    /// For an engine on a card.
    #[cfg(feature = "cuda")]
    pub(crate) fn on_card(driver: &Arc<CudaDriver>) -> crate::Result<Self> {
        Ok(Self { given: AtomicU64::default(), mark: Some(PinnedCounter::new(Arc::clone(driver))?) })
    }

    /// Gives one once `stream` has done what is on it. While `stream` is being captured this becomes a node of the graph, which gives one
    /// each time it runs, so the mark has to stay for as long as the process.
    #[cfg(feature = "cuda")]
    pub(crate) fn give_behind(&'static self, stream: StreamHandle) -> crate::Result<()> {
        self.mark.as_ref().map_or(Ok(()), |mark| mark.set_behind(stream))
    }

    /// Calls `told` when there are new signs, on a thread of its own, until `run` is over. Several between two looks count as one.
    /// An FFmpeg that `run` starts gives them too as it gets on: a finished video isn't lost because writing it takes long.
    ///
    /// A sign doesn't say whose it is: it counts for everyone who listens on this engine. That is right only as long as one run at a time
    /// computes on it, or those that do take turns in one worker, as chats do: another's signs would hide that this one hangs.
    pub fn with<T>(&self, told: impl Fn(Life) + Send, run: impl FnOnce() -> T) -> T {
        struct Over<'a>(&'a Mutex<bool>, &'a Condvar);
        impl Drop for Over<'_> {
            fn drop(&mut self) {
                *self.0.lock().unwrap_or_else(PoisonError::into_inner) = true;
                self.1.notify_all();
            }
        }
        let (over, ends) = (&Mutex::new(false), &Condvar::new());
        // Of this run alone: an FFmpeg left over from another one gives its signs to nobody.
        let encoders = Arc::new(strassen_media::signs::Heard::default());
        let given = || (self.given(), encoders.got_on.load(Ordering::Acquire));
        let busy = || encoders.busy.load(Ordering::Acquire);
        let (mut seen, mut seen_busy, mut got_on) = (given(), busy(), Instant::now());
        std::thread::scope(|scope| {
            let _over = Over(over, ends);
            scope.spawn(move || {
                loop {
                    let guard = over.lock().unwrap_or_else(PoisonError::into_inner);
                    let looked = ends.wait_timeout_while(guard, LOOK_EVERY, |over| !*over);
                    let over = *looked.unwrap_or_else(PoisonError::into_inner).0;
                    let now = given();
                    let now_busy = busy();
                    if now != seen {
                        (seen, got_on) = (now, Instant::now());
                        told(Life::GetsOn);
                    } else if now_busy != seen_busy {
                        told(Life::Busy(got_on.elapsed()));
                    }
                    seen_busy = now_busy;
                    if over {
                        break;
                    }
                }
            });
            strassen_media::signs::counted_in(&encoders, run)
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use super::*;
    use crate::author::{MemoryWeightResolver, Net, compile_plan_for};
    use crate::exec::graph::TensorDesc;
    use crate::exec::{HardwareBudget, LiveExecBackend};
    use crate::SmArch;
    use crate::prelude::DType;

    /// The signs of `blocks` blocks of a linear layer of `width` for `rows` tokens on a card of `vram_gb`.
    fn signs(blocks: usize, rows: usize, width: usize, vram_gb: u64) -> SignPlan {
        let mut weights = MemoryWeightResolver::new();
        for block in 0..blocks {
            weights.insert_bf16("model", format!("blocks.{block}.proj.weight"), [width, width]).unwrap();
        }
        let graph = Net::record(&[("x", TensorDesc::contiguous([rows, width], DType::Bf16))], &weights, |net, inputs| {
            let mut x = inputs[0];
            for block in 0..blocks {
                x = net.block(block, "blocks", |net| net.linear("proj", x, width))?;
            }
            Ok(x)
        })
        .unwrap();
        let budget = HardwareBudget {
            usable_vram_bytes: vram_gb * 1_000_000_000,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 20.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
        let backend = LiveExecBackend::new(crate::Engine::cpu(SmArch::Sm120));
        compile_plan_for(&graph, &backend, &budget).unwrap().primary().unwrap().signs.clone()
    }

    #[test]
    fn a_long_step_gives_signs_all_along_and_a_short_one_none() {
        // 140,000 tokens, as in a video of 15 s with a clip: 4.7 * 10^12 a block.
        let long = signs(48, 140_000, 4096, 24);
        assert_eq!(long.after.len(), 9, "behind every fifth of 48 blocks");
        assert!(long.rest > 0 && long.rest < WORK_PER_SIGN);
        // A picture of 4,096 tokens, and one token of a chat.
        for (rows, width) in [(4096, 3072), (1, 4096)] {
            let short = signs(32, rows, width, 24);
            assert_eq!(short.after, []);
            assert!(short.rest > 0 && short.rest < WORK_PER_SIGN);
        }
    }

    #[test]
    fn reading_weights_for_every_step_is_work_too() {
        // 32 blocks of 0.5 GB for a single token: little to compute, but 17 GB to read where they don't fit.
        assert_eq!(signs(32, 1, 16_384, 24).after, []);
        let streamed = signs(32, 1, 16_384, 4).after.len();
        assert!((6..=8).contains(&streamed), "{streamed} signs");
    }

    #[test]
    fn many_short_runs_add_up_to_a_sign() {
        let one = signs(1, 140_000, 4096, 24);
        assert_eq!(one.after, []);
        let (mut since, mut runs) = (0, 0);
        while since < WORK_PER_SIGN {
            since = one.since(since);
            runs += 1;
        }
        assert_eq!(runs, 5);
    }

    #[test]
    fn who_waits_is_told_of_signs_of_this_run_and_of_nothing_else() {
        let (signs, told) = (Signs::default(), AtomicUsize::new(0));
        let tell = |life| { assert_eq!(life, Life::GetsOn); told.fetch_add(1, Ordering::Relaxed); };
        // One of the run before isn't one of this run, and a run that hangs is silent.
        signs.give();
        signs.with(tell, || std::thread::sleep(LOOK_EVERY * 3 / 2));
        assert_eq!(told.load(Ordering::Relaxed), 0);

        signs.with(tell, || {
            signs.give();
            while told.load(Ordering::Relaxed) == 0 {
                std::thread::yield_now();
            }
        });
        signs.with(tell, || signs.give());
        assert_eq!(told.load(Ordering::Relaxed), 2, "the last one isn't left out");

        // An encoder is fed on a thread of its own. Were one left over, it wouldn't hide that the next run hangs.
        let encoder = signs.with(tell, || {
            let encoder = strassen_media::signs::Sign::of_this_run().unwrap();
            let gives = encoder.clone();
            std::thread::spawn(move || gives.give()).join().unwrap();
            encoder
        });
        assert_eq!(told.load(Ordering::Relaxed), 3);
        signs.with(tell, || encoder.give());
        assert_eq!(told.into_inner(), 3, "one of another run's encoder");

        // Only busy is something else, and says for how long.
        let said = Mutex::new(vec![]);
        signs.with(|life| said.lock().unwrap().push(life), || {
            let encoder = strassen_media::signs::Sign::of_this_run().unwrap();
            for _ in 0..3 {
                std::thread::sleep(LOOK_EVERY);
                encoder.busy();
            }
        });
        let said = said.into_inner().unwrap();
        assert!(said.iter().all(|life| matches!(life, Life::Busy(_))) && matches!(said.last(), Some(Life::Busy(quiet)) if *quiet >= LOOK_EVERY * 2), "{said:?}");
    }

    /// A graph recorded on a card keeps its signs: each run gives them, the first as well as the replayed ones, and computes the same.
    #[cfg(feature = "cuda")]
    #[test]
    fn a_recorded_graph_gives_its_signs_each_time_it_runs() {
        use std::{collections::BTreeMap, sync::Arc};

        use crate::author::CheckpointWeightStore;
        use crate::exec::{LiveBackendConfig, WeightByteSource};

        const BLOCKS: usize = 3;
        const WIDTH: usize = 256;
        let Ok(engine) = crate::Engine::cuda(crate::EngineConfig::default()) else {
            eprintln!("[skip] a_recorded_graph_gives_its_signs_each_time_it_runs: no CUDA GPU");
            return;
        };
        let store = Arc::new(CheckpointWeightStore::new());
        for block in 0..BLOCKS {
            let weight: Vec<f32> = (0..WIDTH * WIDTH).map(|i| ((i * 7 + block) % 17) as f32 / 170.0 - 0.05).collect();
            store.insert_f32("model", format!("blocks.{block}.proj.weight"), [WIDTH, WIDTH], &weight).unwrap();
        }
        let graph = Net::record(&[("x", TensorDesc::contiguous([4, WIDTH], DType::F32))], store.as_ref(), |net, inputs| {
            let mut x = inputs[0];
            for block in 0..BLOCKS {
                x = net.block(block, "blocks", |net| net.linear("proj", x, WIDTH))?;
            }
            Ok(x)
        })
        .unwrap();
        let x: Vec<u8> = (0..4 * WIDTH).flat_map(|i| ((i % 13) as f32 / 13.0).to_le_bytes()).collect();
        let inputs = BTreeMap::from([(graph.inputs[0], x)]);
        let budget = HardwareBudget {
            usable_vram_bytes: 512 << 20,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 20.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
        let ends: Vec<NodeId> = graph.nodes.iter().filter(|node| matches!(node.op, OpKind::BlockExit(_))).map(|node| node.id).collect();
        assert_eq!(ends.len(), BLOCKS);

        let runs = |after: Vec<NodeId>| {
            let mut backend = LiveExecBackend::with_config(
                Arc::clone(&engine),
                LiveBackendConfig { enable_cuda_graphs: true, ..LiveBackendConfig::default() },
            );
            backend.bind_weight_source(Arc::clone(&store) as Arc<dyn WeightByteSource>);
            let mut plan = compile_plan_for(&graph, &backend, &budget).unwrap().primary().unwrap().clone();
            assert_eq!(plan.signs.after, [], "too little work for a sign of its own");
            plan.signs.after = after;
            let runs: Vec<_> = (0..3)
                .map(|_| {
                    let before = engine.signs().given();
                    let out = backend.execute_plan_with_graph_capture(&graph, &plan, &inputs).unwrap();
                    (out.outputs[&graph.outputs[0]].clone(), engine.signs().given() - before)
                })
                .collect();
            assert_eq!((backend.stats().cuda_graph_captures, backend.stats().cuda_graph_replays), (1, 2));
            runs
        };
        let (with, without) = (runs(ends), runs(Vec::new()));
        let signs = |runs: &[(Vec<u8>, u64)]| runs.iter().map(|(_, signs)| *signs).collect::<Vec<_>>();
        let loading = signs(&without)[0];
        assert_eq!(signs(&without), [loading, 0, 0], "only the first run reads weights");
        assert_eq!(signs(&with), [loading + 1, 1, 1], "a run's marks between two looks are one sign");
        for ((a, _), (b, _)) in with.iter().zip(&without) {
            assert_eq!(a, b);
        }
    }
}
