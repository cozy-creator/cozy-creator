//! A mixture of experts that keeps only some of them on the card.
//!
//! All of a layer's experts stay in page-locked RAM. The card has room for `count` of them, one to a slot, behind a
//! table of who is where and when each slot was last used. A step of up to eight tokens changes the table and copies
//! what it lacks with two kernels, inside the captured graph (`csrc/custom/moe_expert_slots.cu`). A prompt can pick more
//! experts than there are slots, so the table is read back and the prompt planned here, by the same rule, in waves.

use serde::{Deserialize, Serialize};

use super::graph::{FfnAct, MoeExpertWeights, WeightEncoding, WeightRef};

/// Words before a table's lists: the step, the slots, the copies the last step planned, and all copies and picks so far.
pub(crate) const HEADER: usize = 16;
/// The lists, of one word for each expert: the expert in a slot, the step a slot was last used in, and an expert's slot.
/// Behind them lie the planned copies, which only the kernels read.
const SLOT_EXPERT: usize = 0;
const LAST_USE: usize = 1;
const EXPERT_SLOT: usize = 2;
const LISTS: usize = 5;

/// Most experts a layer can have; the kernel plans in shared memory.
const MAX_EXPERTS: usize = 1024;

/// In the key of a layer's room on the card, between the weights' own key and the number of slots.
pub(crate) const ROOM: &str = "::experts/";

/// The slots of one mixture layer.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ExpertSlots {
    /// How many experts are on the card.
    pub count: usize,
    /// Bytes of an expert's gate, up and down, which lie side by side in a slot.
    pub parts: [u64; 3],
    /// Bytes from one slot to the next: whole blocks of every part's encoding, so that a slot number is all the
    /// products need.
    pub stride: u64,
    /// The layer's room on the card, the table and then the slots, in the place of its expert weights.
    pub room: WeightRef,
}

impl ExpertSlots {
    /// Slots for `count` of a layer's `experts`, or why it can't have them.
    pub(crate) fn new(
        count: usize,
        experts: usize,
        top_k: usize,
        hidden: usize,
        act: FfnAct,
        weights: Option<&MoeExpertWeights>,
    ) -> Result<Self, String> {
        let gated = weights.and_then(|w| Some((w, w.gate_proj.as_ref()?)));
        let Some((w, gate)) = gated.filter(|_| act == FfnAct::SwiGlu) else {
            return Err("only packed SwiGLU experts can be kept in slots".into());
        };
        // One product makes gate and up of a whole prompt; made apart, the activation would run over earlier waves again.
        let fused = matches!(
            gate.encoding,
            WeightEncoding::GgmlQ4K | WeightEncoding::GgmlQ5K | WeightEncoding::GgmlQ6K | WeightEncoding::GgmlQ8_0
        ) && gate.encoding == w.up_proj.encoding
            && hidden.is_multiple_of(128);
        if !fused || !w.down_proj.encoding.is_ggml() {
            return Err(format!(
                "no slots for experts in {}, {} and {}",
                gate.encoding, w.up_proj.encoding, w.down_proj.encoding
            ));
        }
        if count < top_k || experts > MAX_EXPERTS {
            return Err(format!("{count} slots don't serve {top_k} experts a token of {experts}"));
        }
        let refs = [gate, &w.up_proj, &w.down_proj];
        let parts = refs.map(|r| r.bytes / experts as u64);
        // The copy moves 16 bytes at a time.
        let unit = refs
            .iter()
            .filter_map(|r| r.encoding.device_bytes(&[256]))
            .fold(16, |a, b| a / gcd(a, b) * b);
        let stride = parts.iter().sum::<u64>().next_multiple_of(unit);
        let (slot, key) = w.up_proj.scoped_cache_key();
        let bytes = table_bytes(experts) + stride * count as u64;
        let room = WeightRef::new(slot, format!("{key}{ROOM}{count}"), bytes, w.up_proj.encoding);
        Ok(Self { count, parts, stride, room })
    }

    /// Where the slots begin in the room.
    pub(crate) fn first(&self) -> u64 {
        self.room.bytes - self.stride * self.count as u64
    }
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

fn table_bytes(experts: usize) -> u64 {
    ((HEADER + LISTS * experts) as u64 * 4).next_multiple_of(256)
}

/// A layer's table, for a prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SlotTable {
    words: Vec<i32>,
    experts: usize,
}

impl SlotTable {
    pub(crate) fn empty(slots: usize, experts: usize) -> Self {
        let mut words = vec![0; table_bytes(experts) as usize / 4];
        words[1] = slots as i32;
        for list in [SLOT_EXPERT, EXPERT_SLOT] {
            words[HEADER + list * experts..][..experts].fill(-1);
        }
        Self { words, experts }
    }

    pub(crate) fn from_bytes(bytes: &[u8], experts: usize) -> Self {
        let words = bytes.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        Self { words: words.collect(), experts }
    }

    pub(crate) fn to_bytes(&self) -> Vec<u8> {
        self.words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn at(&mut self, list: usize, i: usize) -> &mut i32 {
        &mut self.words[HEADER + list * self.experts + i]
    }

    pub(crate) fn slot_of(&self, expert: usize) -> Option<usize> {
        usize::try_from(self.words[HEADER + EXPERT_SLOT * self.experts + expert]).ok()
    }

    /// Experts copied in, and picked, since the table was last emptied.
    pub(crate) fn copied_and_picked(&self) -> (u32, u32) {
        (self.words[3] as u32, self.words[4] as u32)
    }

    /// `picked`, each once, in groups that fit the slots: those on the card first, before another takes their slot.
    pub(crate) fn waves(&self, picked: &[usize]) -> Vec<Vec<usize>> {
        let mut once = picked.to_vec();
        once.sort_unstable();
        once.dedup();
        once.sort_by_key(|&e| self.slot_of(e).is_none());
        once.chunks(self.words[1].max(1) as usize).map(<[usize]>::to_vec).collect()
    }

    /// Gives every expert of one wave a slot. A missing one gets the slot unused for longest that the wave doesn't need,
    /// the lowest of equals. Returns the experts to copy in, with their slots.
    pub(crate) fn place(&mut self, wave: &[usize]) -> Vec<(usize, usize)> {
        let now = self.words[0].wrapping_add(1);
        self.words[0] = now;
        for &e in wave {
            if let Some(slot) = self.slot_of(e) {
                *self.at(LAST_USE, slot) = now;
            }
        }
        let mut copies = Vec::new();
        for &e in wave {
            if self.slot_of(e).is_some() {
                continue;
            }
            let free = (0..self.words[1] as usize)
                .map(|slot| (*self.at(LAST_USE, slot), slot))
                .filter(|&(used, _)| used != now)
                .min();
            let Some((_, slot)) = free else { break };
            if let Ok(old) = usize::try_from(*self.at(SLOT_EXPERT, slot)) {
                *self.at(EXPERT_SLOT, old) = -1;
            }
            *self.at(SLOT_EXPERT, slot) = e as i32;
            *self.at(EXPERT_SLOT, e) = slot as i32;
            *self.at(LAST_USE, slot) = now;
            copies.push((e, slot));
        }
        self.words[3] = self.words[3].wrapping_add(copies.len() as i32);
        copies
    }

    /// A `mmq` tile list for one wave: its experts under their slots' numbers, all other tiles empty. A tile is four
    /// words, the expert, its first column, the column after its last, and nothing.
    pub(crate) fn tiles_of(&self, wave: &[usize], tiles: &[u8]) -> Vec<u8> {
        let mut out = tiles.to_vec();
        for tile in out.chunks_exact_mut(16) {
            let expert = i32::from_le_bytes([tile[0], tile[1], tile[2], tile[3]]) as usize;
            match self.slot_of(expert).filter(|_| wave.contains(&expert)) {
                Some(slot) => tile[..4].copy_from_slice(&(slot as i32).to_le_bytes()),
                None => {
                    tile[..4].fill(0);
                    tile.copy_within(4..8, 8);
                }
            }
        }
        out
    }

    pub(crate) fn count_picks(&mut self, picks: usize) {
        self.words[4] = self.words[4].wrapping_add(picks as i32);
    }
}

/// Whether a run that moves experts is under way. One that stops early, by an error or a cancel, can leave a table that
/// names an expert whose copy never ran. A later step would use whatever lies in that slot and give wrong words, so
/// after such a run every table is emptied before it is read again.
#[derive(Debug, Default)]
pub(crate) struct RunMark {
    open: bool,
}

impl RunMark {
    /// Begins a run. True if the one before it never finished.
    #[must_use]
    pub(crate) fn begin(&mut self) -> bool {
        std::mem::replace(&mut self.open, true)
    }

    pub(crate) fn finish(&mut self) {
        self.open = false;
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::author::{CheckpointWeightStore, Net};
    use crate::exec::check::verify_schedule;
    use crate::exec::graph::{DType, Moe, MoeKeys, OpGraph, Router, TensorDesc};
    use crate::exec::kernels::ExecTarget;
    use crate::exec::planner::{HardwareBudget, compile_plan_ladder_prepared};

    pub(crate) const EXPERTS: usize = 64;
    pub(crate) const TOP_K: usize = 2;
    pub(crate) const DIM: usize = 256;

    pub(crate) fn noise(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed >> 11
    }

    pub(crate) fn budget() -> HardwareBudget {
        HardwareBudget {
            usable_vram_bytes: 1 << 30,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        }
    }

    /// The weights of a mixture in Qwen4's encodings: Q4_K gate and up, Q6_K down.
    pub(crate) fn mixture() -> Arc<CheckpointWeightStore> {
        let mut seed = 0x9e37_79b9_7f4a_7c15;
        let store = Arc::new(CheckpointWeightStore::new());
        let router: Vec<f32> =
            (0..EXPERTS * DIM).map(|_| (noise(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
        store.insert_f32("model", "ffn_gate_inp.weight", [EXPERTS, DIM], &router).unwrap();
        // 0.002 and 0.001 in F16, at the block's scale fields.
        let (q4, q6) = ((WeightEncoding::GgmlQ4K, 144, &[0, 2][..]), (WeightEncoding::GgmlQ6K, 210, &[208][..]));
        for (name, (encoding, block, scales)) in [("gate", q4), ("up", q4), ("down", q6)] {
            let mut bytes: Vec<u8> = (0..EXPERTS * DIM * block).map(|_| noise(&mut seed) as u8).collect();
            for b in bytes.chunks_exact_mut(block) {
                for &at in scales {
                    b[at..at + 2].copy_from_slice(&0x1419_u16.to_le_bytes());
                }
            }
            let key = format!("ffn_{name}_exps.weight");
            store.insert_bytes("model", &key, vec![EXPERTS, DIM, DIM], encoding, bytes).unwrap();
        }
        store
    }

    pub(crate) fn graph(store: &CheckpointWeightStore, tokens: usize) -> OpGraph {
        let x = TensorDesc::contiguous(vec![1, tokens, DIM], DType::F32);
        let keys = MoeKeys {
            router: "ffn_gate_inp".into(),
            expert_prefix: "experts".into(),
            shared_prefix: None,
            gate_proj: "ffn_gate_exps".into(),
            up_proj: "ffn_up_exps".into(),
            down_proj: "ffn_down_exps".into(),
            packed_experts: true,
        };
        let moe = Moe {
            experts: EXPERTS,
            top_k: TOP_K,
            shared: 0,
            hidden: DIM,
            act: FfnAct::SwiGlu,
            router: Router::default(),
            keys,
        };
        Net::record(&[("x", x)], store, |net, xs| net.moe("", xs[0], &moe)).unwrap()
    }

    #[test]
    fn the_plan_has_room_for_the_slots_and_not_for_all_experts() {
        let whole = graph(&mixture(), 1);
        let slots = whole.clone().with_expert_slots(8).unwrap();
        // 36,864 bytes each of gate and up, 53,760 of down, to the next multiple of lcm(16, 144, 210).
        let (table, stride) = (1536, 131_040);
        let (_, (room, ..)) = slots.expert_rooms().into_iter().next().unwrap();
        assert_eq!((room.parts, room.stride, room.room.bytes), ([36_864, 36_864, 53_760], stride, table + 8 * stride));
        assert_eq!(whole.pinned_weight_bytes - slots.pinned_weight_bytes, 64 * 127_488 - (table + 8 * stride));
        assert_ne!(whole.fingerprint, slots.fingerprint);
        let peak = |g: &OpGraph| {
            let plan = compile_plan_ladder_prepared(g, ExecTarget::Sm120, &budget(), |_, _| Ok(1 << 20))
                .unwrap()
                .plans
                .remove(0);
            verify_schedule(g, &plan).unwrap();
            plan.peak_total_vram_bytes
        };
        assert!(peak(&slots) + (4 << 20) < peak(&whole));

        assert_eq!(whole.clone().with_expert_slots(EXPERTS).unwrap(), whole);
        assert!(whole.with_expert_slots(1).is_err(), "a token uses two");
    }

    /// What the card does with a step: the table changes, the copies run, the products read the slots.
    struct Card {
        table: SlotTable,
        slots: Vec<Option<usize>>,
        mark: RunMark,
    }

    impl Card {
        fn step(&mut self, picked: &[usize], stop_before_the_copy: bool) -> Result<usize, ()> {
            if self.mark.begin() {
                self.table = SlotTable::empty(self.slots.len(), self.table.experts);
            }
            let mut copied = 0;
            for wave in self.table.waves(picked) {
                let copies = self.table.place(&wave);
                if stop_before_the_copy {
                    return Err(());
                }
                copied += copies.len();
                for (expert, slot) in copies {
                    self.slots[slot] = Some(expert);
                }
                for expert in wave {
                    let slot = self.table.slot_of(expert).expect("every expert of a wave has a slot");
                    assert_eq!(self.slots[slot], Some(expert), "slot {slot} holds another expert");
                }
            }
            self.mark.finish();
            Ok(copied)
        }
    }

    fn card(slots: usize, experts: usize) -> Card {
        Card { table: SlotTable::empty(slots, experts), slots: vec![None; slots], mark: RunMark::default() }
    }

    /// Steps of 8 to 24 picks and, now and then, a prompt that picks most of the 64.
    fn picks(step: usize) -> Vec<usize> {
        let n = if step % 17 == 0 { 200 } else { 8 << (step % 2) };
        (0..n).map(|i| (step * 7 + i * i * 5 + (step * i) % 11) % 64).collect()
    }

    #[test]
    fn every_picked_expert_is_in_its_slot_and_the_least_recently_used_go() {
        let mut card = card(20, 64);
        for step in 0..500 {
            card.step(&picks(step), false).unwrap();
            card.table = SlotTable::from_bytes(&card.table.to_bytes(), 64);
        }
        let mut lru = self::card(3, 8);
        assert_eq!(lru.step(&[0, 1, 2], false), Ok(3));
        assert_eq!(lru.step(&[0], false), Ok(0));
        assert_eq!(lru.step(&[5], false), Ok(1));
        assert_eq!((lru.table.slot_of(5), lru.table.slot_of(1)), (Some(1), None), "1 and 2 are as old, 1 has the lower slot");
        assert_eq!(lru.table.copied_and_picked().0, 4);
    }

    /// Fails if `RunMark::begin` always says the last run finished.
    #[test]
    fn a_run_that_stops_before_its_copies_leaves_no_expert_in_the_wrong_slot() {
        let mut card = card(20, 64);
        for step in 0..500 {
            let stopped = step % 5 == 3;
            assert_eq!(card.step(&picks(step), stopped).is_err(), stopped);
            card.step(&picks(step), false).unwrap();
        }
    }
}
