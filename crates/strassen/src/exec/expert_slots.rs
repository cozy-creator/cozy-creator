//! A mixture of experts that keeps only some of them on the card.
//!
//! All of a layer's experts stay in page-locked RAM. The card has room for `count` of them, one to a slot, behind a
//! table of who is where and when each slot was last used. A step of up to eight tokens changes the table and copies
//! what it lacks with two kernels, inside the captured graph (`csrc/custom/moe_expert_slots.cu`). Where RAM can't be page-locked for
//! enough layers, a function on the host reads what a step lacks from the model's file, between the two. A prompt can pick more
//! experts than there are slots, so the table is read back and the prompt planned here, by the same rule, in waves.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use super::graph::{FfnAct, GraphFingerprint, MoeExpertWeights, OpGraph, WeightEncoding, WeightRef};
use super::planner::VMM_PAGE_GRANULARITY_BYTES;

/// Words before a table's lists: the step, the slots, the copies the last step planned, and all copies and picks so far.
pub(crate) const HEADER: usize = 16;
/// The lists, of one word for each expert: the expert in a slot, the step a slot was last used in, and an expert's slot.
/// Behind them lie the planned copies, which only the kernels read.
const SLOT_EXPERT: usize = 0;
const LAST_USE: usize = 1;
const EXPERT_SLOT: usize = 2;
const LISTS: usize = 5;

/// The copies that a step planned are the lists behind those: the experts, and the slots they go to.
const PLANNED: usize = 3;
/// How many it planned, in the header.
const COPIES: usize = 2;

/// Most experts that a captured step can lack in one layer: eight tokens of eight each.
pub(crate) const MOST_LACKED: usize = 64;

/// The words of the small table with which the copy kernel takes experts from the first pieces of locked RAM, one behind the other.
pub(crate) const SMALL_TABLE: usize = HEADER + LISTS * MOST_LACKED;

/// The experts that a step planned to copy, by its layer's `table`. `small` gets the table for the copy kernel.
pub(crate) fn lacked(table: &[i32], experts: usize, small: &mut [i32]) -> Vec<usize> {
    let n = usize::try_from(table[COPIES]).unwrap_or(0).min(MOST_LACKED);
    let list = |at: usize| &table[HEADER + at * experts..][..n];
    small[COPIES] = n as i32;
    for (i, slot) in list(PLANNED + 1).iter().enumerate() {
        small[HEADER + PLANNED * MOST_LACKED + i] = i as i32;
        small[HEADER + (PLANNED + 1) * MOST_LACKED + i] = *slot;
    }
    list(PLANNED).iter().map(|&expert| expert as usize).collect()
}

/// Most experts a layer can have; the kernel plans in shared memory.
const MAX_EXPERTS: usize = 1024;

/// In the key of a layer's room on the card, between the weights' own key and the number of slots.
pub(crate) const ROOM: &str = "::experts/";

/// Which of a model's mixtures keep only some experts on the card: the first `layers`, with `slots` each.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SlotLayers {
    pub layers: usize,
    pub slots: usize,
}

impl SlotLayers {
    /// `slots` for every mixture.
    pub fn every(slots: usize) -> Self {
        Self { layers: usize::MAX, slots }
    }

    /// The slots of mixture `layer` with its `experts`; `None` if it stays whole.
    pub(crate) fn of(self, layer: usize, experts: usize) -> Option<usize> {
        (layer < self.layers && self.slots < experts).then_some(self.slots)
    }
}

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
        let room = WeightRef::new(slot, format!("{key}{ROOM}0"), table_bytes(experts), w.up_proj.encoding);
        Ok(Self { count: 0, parts, stride, room }.with_count(count))
    }

    /// The same layer with another number of slots.
    pub(crate) fn with_count(&self, count: usize) -> Self {
        let key = self.room.key.split_once(ROOM).map_or("", |(weights, _)| weights);
        let bytes = self.first() + self.stride * count as u64;
        let room = WeightRef::new(self.room.slot.clone(), format!("{key}{ROOM}{count}"), bytes, self.room.encoding);
        Self { count, room, ..self.clone() }
    }

    /// Where the slots begin in the room.
    pub(crate) fn first(&self) -> u64 {
        self.room.bytes - self.stride * self.count as u64
    }
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// A mixture layer whose experts can leave the card.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ExpertLayer {
    pub experts: usize,
    pub top_k: usize,
    pub weights: MoeExpertWeights,
    /// Its slots, of whatever number.
    pub slots: ExpertSlots,
}

impl ExpertLayer {
    /// The fewest slots it gets by itself: a tenth of the experts, the smallest share measured (97 tokens/s against 182
    /// with all on the card, `qwen4-35b-a3b` on an RTX 5090), and what two tokens can pick.
    fn fewest(&self) -> usize {
        self.experts.div_ceil(10).max(self.bare_least())
    }

    /// Only for a card that has no room for [`Self::fewest`], whoever is on it: what two tokens can pick. More of them are
    /// copied for each token, but not the whole layer (cr-748).
    fn bare_least(&self) -> usize {
        (2 * self.top_k).min(self.experts)
    }

    /// What it takes on the card with `slots`, or with all its experts, in whole pages.
    fn bytes(&self, slots: Option<usize>) -> u64 {
        let bytes = match slots {
            Some(count) => self.slots.first() + self.slots.stride * count as u64,
            None => self.weights.parts().map(|w| w.bytes).sum(),
        };
        bytes.next_multiple_of(VMM_PAGE_GRANULARITY_BYTES)
    }

    /// What all its experts take in RAM.
    pub(crate) fn bytes_in_ram(&self) -> u64 {
        self.slots.stride * self.experts as u64
    }
}

/// How much of the card there is for a language model.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ExpertLimits {
    /// All it may hold.
    pub held: u64,
    /// What the planner lets a step take with its weights. The state of the chats isn't in that.
    pub planned: u64,
}

/// Left free when slots are chosen, so that a growing chat rarely changes them: some 15,000 tokens of `qwen4-35b-a3b`.
/// While all experts are on the card less is enough, as nothing of them takes RAM then.
const SPARE_BYTES: u64 = 512 << 20;
const SPARE_BYTES_WITH_ALL: u64 = 128 << 20;
/// The most steps to stream before the experts are tried again: ten times what a try in vain costs.
const MOST_STREAMED: u64 = 64;
/// Steps with slots before it's asked whether experts come back from them, and then after twice as many each time.
const FIRST_ASKED: u64 = 16;
/// How many bytes slots copy from page-locked RAM while one is loaded otherwise, or leaves for RAM: 7.8 GB of experts and 3.9 of a chat
/// took 1.9 s (`qwen4-35b-a3b` on an RTX 4090), at a bus of 25 GB/s.
const MOVES_COST: u64 = 4;

/// What a model has on the card that isn't known before it runs, as kernels and tables: 575 MiB at most (`qwen4-35b-a3b` on an RTX 5090).
const BESIDE_BYTES: u64 = 640 << 20;

/// What expert slots were chosen for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ExpertFitted {
    /// A step of this kind, and its layers aren't streamed.
    pub step: bool,
    /// Whether to ask in a step of an answer if experts come back from slots.
    pub due: bool,
    pub draft_head: bool,
}

/// What a loaded language model needs on the card, over all kinds of steps it has run, and which experts that leaves room
/// for. It belongs to the model, not to a chat.
///
/// As few layers as will do get slots, for half their experts: a megabyte freed there costs a token the least time, less
/// than a quarter of what it costs with nearly all experts of every layer on the card, and the other layers need no RAM.
/// Only when every layer has slots, or RAM is short, are there fewer than half.
#[derive(Debug, Default)]
pub(crate) struct ExpertFit {
    pub layers: Vec<ExpertLayer>,
    /// The revision of the weights and of their adapters.
    pub weights: (u64, u64),
    /// The weights that stay, the draft head's too, by their key.
    pub stays: BTreeMap<(String, String), u64>,
    /// The largest arena, scratches and outputs of any step; each is kept for the others.
    pub step: [u64; 4],
    /// The most that the plan of a step counts beside the experts.
    pub plan: u64,
    /// The kinds of steps that are counted.
    pub seen: BTreeSet<GraphFingerprint>,
    /// What the pieces of a prompt need beyond that.
    prompt: PromptSteps,
    /// What the step reads that comes now.
    pub reads: Reads,
    pub draft_head: bool,
    /// Whether any of the model's weights were on the card when it was last looked at.
    pub loaded: bool,
    /// `None` for all experts, or for a card that is too small for the fewest.
    pub slots: Option<SlotLayers>,
    /// Whether what isn't in the slots is read from the model's file, as RAM can't be page-locked for enough layers. It stays so until
    /// the model is loaded another time, or other programs give RAM back that was asked for.
    pub in_file: bool,
    /// Whether it can be.
    pub can_read_file: bool,
    chosen: bool,
    /// Whether all experts, or those in the slots, are on the card, rather than streamed with their layers.
    pub resident: bool,
    /// What the running chat kept when it was last looked at.
    state: u64,
    /// How much of that is new with this step, as after a question.
    pub grows: u64,
    /// What steps needed beyond all that is counted.
    uncounted: u64,
    /// Bytes that each layer's slots have copied in while its experts could have come back.
    pub copied: Vec<u64>,
    /// What they had copied in when that became possible. `None` while it isn't.
    copied_before: Option<Vec<u64>>,
    /// Bytes of idle tensors on the card, as saved chats.
    idle: u64,
    /// Whether a word has just been written. Only then do experts come back from slots: loading them would hold up a first word.
    pub within_answer: bool,
    /// The first layers whose experts RAM could be page-locked for, once it couldn't be for all that should have left.
    ram_for: Option<usize>,
    /// How many layers had slots before other programs needed the RAM of some.
    pub gave_back: Option<usize>,
    /// Steps run since one lacked memory or experts came back from being streamed, a draft head's too.
    pub steps: u64,
    /// How many to stream before a lack of memory is taken to be over, and what the chat kept that met it.
    wait: u64,
    lacked_with: u64,
    /// Of those steps, the one from which experts could come back from slots, and the one at which to ask next whether they do.
    since: u64,
    ask_at: u64,
}

/// What a language model's step reads.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum Reads {
    /// The words of an answer.
    #[default]
    Words,
    /// All that is left of a prompt.
    Prompt,
    /// One of several pieces of a prompt. Thousands of tokens pick every expert: copying them into a few slots takes 2.6 times as
    /// long as whole layers do, and a change between the two seconds. So all pieces are read in the way that the first one began,
    /// and never with fewer slots than usual (cr-748).
    Piece { first: bool },
}

/// What reading a prompt needs, counted as [`ExpertFit::step`], [`ExpertFit::plan`] and [`ExpertFit::seen`] are.
#[derive(Debug, Default)]
struct PromptSteps {
    step: [u64; 4],
    plan: u64,
    seen: BTreeSet<GraphFingerprint>,
}

impl ExpertFit {
    pub(crate) fn of(layers: Vec<ExpertLayer>, weights: (u64, u64)) -> Self {
        Self { layers, weights, ..Self::default() }
    }

    /// For other layers, or other weights in them.
    pub(crate) fn begin_anew(&mut self, layers: Vec<ExpertLayer>, weights: (u64, u64)) {
        *self = Self { reads: self.reads, ..Self::of(layers, weights) };
    }

    /// Whether it is that of the model in this weight slot, as it is now.
    pub(crate) fn is_of(&self, slot: &str, weights: (u64, u64)) -> bool {
        self.weights == weights && self.layers.first().is_some_and(|layer| layer.weights.up_proj.slot == slot)
    }

    /// Counts a kind of step, of which `step` is the arena, the scratches and the outputs.
    pub(crate) fn count(&mut self, graph: &OpGraph, step: [u64; 4], draft_head: bool) {
        let (largest, most, seen) = match self.reads {
            Reads::Words => (&mut self.step, &mut self.plan, &mut self.seen),
            _ => (&mut self.prompt.step, &mut self.prompt.plan, &mut self.prompt.seen),
        };
        *largest = std::array::from_fn(|i| largest[i].max(step[i]));
        // A draft head keeps all its experts on the card.
        let stay = graph.weight_bytes(draft_head);
        if !draft_head {
            // A plan counts each block in whole pages, and not what the step returns.
            let pages = (graph.blocks.len() as u64 + 1) * VMM_PAGE_GRANULARITY_BYTES;
            *most = (*most).max(stay.values().sum::<u64>() + step[..3].iter().sum::<u64>() + pages);
        }
        seen.insert(graph.fingerprint);
        self.stays.extend(stay);
        self.draft_head |= draft_head;
    }

    pub(crate) fn has_counted(&self, step: &GraphFingerprint) -> bool {
        self.seen.contains(step) || self.prompt.seen.contains(step)
    }

    /// The prompt is read. What that took goes on counting, so that the choice doesn't change with each question. But not where it
    /// left fewer experts on the card than the answer could have: one long prompt had every later token wait (cr-748).
    pub(crate) fn prompt_is_read(&mut self) {
        if self.chosen && (!self.resident || self.has_too_few()) {
            self.prompt = PromptSteps::default();
        }
        // As while layers are streamed: what a step lacked once isn't lacking for ever.
        if self.has_too_few() {
            self.uncounted /= 2;
        }
    }

    /// Whether the slots are fewer than a model gets where there's room.
    fn has_too_few(&self) -> bool {
        self.slots.is_some_and(|slots| slots.slots < self.fewest())
    }

    /// Whether a long prompt would be read with those.
    pub(crate) fn reads_slowly(&self) -> bool {
        matches!(self.reads, Reads::Piece { .. }) && self.has_too_few()
    }

    pub(crate) fn state(&self) -> u64 {
        self.state
    }

    /// What a card needs for all experts, beside what the chats keep.
    #[cfg(test)]
    pub(crate) fn needed(&self) -> u64 {
        self.taken() - self.state + self.bytes(None)
    }

    fn taken(&self) -> u64 {
        let step = self.step.iter().zip(&self.prompt.step).map(|(&writes, &reads)| writes.max(reads));
        self.stays.values().sum::<u64>() + step.sum::<u64>() + self.state + self.uncounted
    }

    fn planned(&self) -> u64 {
        self.plan.max(self.prompt.plan) + self.uncounted
    }

    fn bytes(&self, slots: Option<SlotLayers>) -> u64 {
        let layers = self.layers.iter().enumerate();
        layers.map(|(i, layer)| layer.bytes(slots.and_then(|s| s.of(i, layer.experts)))).sum()
    }

    /// Whether the experts in `slots`, or all, fit with `spare` bytes left. The plans need less of it: no state grows there.
    fn fits(&self, limits: ExpertLimits, slots: Option<SlotLayers>, spare: u64) -> bool {
        let more = self.bytes(slots) + spare.min(SPARE_BYTES_WITH_ALL);
        self.taken() + self.bytes(slots) + spare <= limits.held && self.planned() + more <= limits.planned
    }

    fn fewest(&self) -> usize {
        self.layers.iter().map(ExpertLayer::fewest).max().unwrap_or(0)
    }

    fn bare_least(&self) -> usize {
        self.layers.iter().map(ExpertLayer::bare_least).max().unwrap_or(0)
    }

    /// Whether to ask if experts come back from slots, though nothing else has changed: a long answer may be worth it.
    pub(crate) fn is_due(&self) -> bool {
        self.resident && self.slots.is_some() && self.steps >= self.ask_at
    }

    /// Whether so much more is free than a choice of slots leaves that the next one won't undo it.
    pub(crate) fn can_come_back(&mut self, limits: ExpertLimits, state: u64) -> bool {
        self.state = state;
        if self.within_answer {
            self.ask_at = self.steps + self.steps.saturating_sub(self.since).max(FIRST_ASKED);
        }
        // Never within the step that lacked memory: what is free goes up and down, and it might never end.
        let (slots, spare) = match self.has_too_few() {
            true => (self.slots.map(|now| SlotLayers { slots: self.fewest(), ..now }), SPARE_BYTES_WITH_ALL),
            false => (self.slots, 3 * SPARE_BYTES),
        };
        let can = self.steps > 0 && slots.is_some() && self.fits(limits, slots, spare);
        if !can {
            self.copied_before = None;
        }
        can
    }

    /// Counts copies for experts that can come back. `have` is what each layer's slots have copied in since it got them. What
    /// they copied while a longer chat needed the room was no loss, as nothing else would have fit. `idle` as in the field.
    pub(crate) fn count_copies(&mut self, have: Vec<u64>, idle: u64) {
        self.idle = idle;
        if self.copied_before.is_none() {
            (self.since, self.ask_at) = (self.steps, self.steps + FIRST_ASKED);
        }
        let before = self.copied_before.get_or_insert_with(|| have.clone());
        before.resize(have.len(), u64::MAX);
        // A layer that got slots anew begins at nothing.
        before.iter_mut().zip(&have).for_each(|(before, have)| *before = (*before).min(*have));
        self.copied = have.iter().zip(before).map(|(have, before)| have - *before).collect();
    }

    /// Whether the slots that `to` changes have copied in as much as it takes to load what `to` keeps there instead, to move
    /// the idle tensors that it has no room beside, and to undo both. So a few short answers move nothing.
    fn worth_it(&self, limits: ExpertLimits, to: Option<SlotLayers>) -> bool {
        let free = limits.held.saturating_sub(self.taken() + self.bytes(to));
        let (mut takes, mut copied) = (2 * MOVES_COST * self.idle.saturating_sub(free), 0u64);
        for (i, layer) in self.layers.iter().enumerate() {
            let [now, then] = [self.slots, to].map(|slots| slots.and_then(|s| s.of(i, layer.experts)));
            if now != then {
                // New slots are filled as the others were.
                takes += 2 * layer.bytes(then) * if then.is_none() { MOVES_COST } else { 1 };
                copied = copied.saturating_add(self.copied.get(i).copied().unwrap_or(0));
            }
        }
        copied >= takes
    }

    /// Chooses the slots if that hasn't been done yet, or if what is needed no longer fits, or if experts can come back
    /// and that is worth it. `state` is what the running chat keeps; `ram` finds page-locked memory for the experts of the
    /// layers it is given. True if they changed.
    pub(crate) fn choose(&mut self, limits: ExpertLimits, state: u64, ram: impl FnMut(&[ExpertLayer]) -> bool) -> bool {
        let come_back = self.can_come_back(limits, state) && !self.reads_slowly();
        let streamed = self.chosen && !self.resident;
        if streamed && self.reads == (Reads::Piece { first: false }) {
            return false;
        }
        if streamed && (self.steps == 0 || (self.steps < self.wait && state + SPARE_BYTES > self.lacked_with)) {
            return false;
        }
        if streamed && self.steps >= self.wait {
            (self.uncounted, self.ram_for) = (self.uncounted / 2, None);
        }
        let before = (self.slots, self.in_file);
        if self.chosen && !come_back && !self.reads_slowly() && self.fits(limits, self.slots, 0) {
            // Also if they were streamed while there was too little room for them.
            self.resident = true;
        } else {
            let (slots, in_file) = match self.fits(limits, None, SPARE_BYTES_WITH_ALL) {
                true => (None, false),
                false => self.slots_that_fit(limits, ram).map_or((None, self.chosen && self.in_file), |(slots, in_file)| (Some(slots), in_file)),
            };
            if come_back && !(self.within_answer && self.worth_it(limits, slots)) {
                return false;
            }
            (self.slots, self.in_file) = (slots, in_file);
            self.resident = self.slots.is_some() || self.fits(limits, None, 0);
            self.chosen = true;
        }
        if streamed && self.resident {
            self.steps = 0;
        }
        let changed = (self.slots, self.in_file) != before;
        if changed {
            (self.since, self.ask_at, self.copied_before) = (self.steps, self.steps + FIRST_ASKED, None);
        }
        changed
    }

    /// And whether the experts are read from the file.
    fn slots_that_fit(&self, limits: ExpertLimits, mut ram: impl FnMut(&[ExpertLayer]) -> bool) -> Option<(SlotLayers, bool)> {
        let all = self.layers.len();
        let half = self.layers.iter().map(|layer| layer.experts / 2).max()?.max(self.fewest());
        let fits = &|layers, slots, spare| self.fits(limits, Some(SlotLayers { layers, slots }), spare);
        // A layer that gets slots later has to be read into page-locked RAM first, 0.1 s each, while somebody waits. So there's
        // room for as much again as the chat grows by now, and for what the driver takes once the model runs.
        let ahead = self.grows.min(SPARE_BYTES) + if self.loaded { 0 } else { BESIDE_BYTES };
        let needed = (1..=all).find(|&layers| fits(layers, half, SPARE_BYTES + ahead)).unwrap_or(all);
        // Idle weights make way for the experts in RAM, so it is asked for only what the card has room for.
        // The fewest stay even with nothing to spare, and fewer still if they don't fit: streaming is many times slower.
        let least = if matches!(self.reads, Reads::Piece { .. }) { self.fewest() } else { self.bare_least() };
        let fitting = |fewest| (1..=needed).rev().take_while(move |&layers| fits(layers, fewest, 0)).map(move |layers| (layers, fewest));
        let mut fitting = [self.fewest(), least].into_iter().flat_map(fitting);
        let most = fitting.clone().next()?;
        // Once they're read from there it stays so: locking all of them would hold up an answer.
        let stay = self.chosen && self.in_file;
        let locked = fitting.find(|&(layers, _)| !stay && layers <= self.ram_for.unwrap_or(all) && ram(&self.layers[..layers]));
        // Reading them from the file takes longer than copying them, but far less than streaming whole layers.
        let file = || self.can_read_file.then_some((most, true));
        let ((layers, fewest), in_file) = locked.map(|locked| (locked, false)).or_else(file)?;
        let slots = (fewest..=half).rev().find(|&slots| fits(layers, slots, SPARE_BYTES)).unwrap_or(fewest);
        Some((SlotLayers { layers, slots }, in_file))
    }

    /// Whether experts can make way for a step of this kind before any weight has to.
    pub(crate) fn can_make_way(&self, step: &GraphFingerprint) -> bool {
        self.resident && !self.layers.is_empty() && self.has_counted(step)
    }

    /// Chooses again after a step found less memory than was counted on: on the card, or in RAM, where the experts of the
    /// first `in_ram` layers are. If there can't be fewer, the weights have to leave with their layers, and the experts are
    /// tried again after a step, or after twice as many as the last time if they had to leave as soon again; a chat that
    /// keeps far less needn't wait. False if they had left already: then another attempt is no use.
    pub(crate) fn choose_fewer(
        &mut self,
        limits: ExpertLimits,
        in_ram: Option<usize>,
        ram: impl FnMut(&[ExpertLayer]) -> bool,
    ) -> bool {
        if self.layers.is_empty() || !self.resident {
            return false;
        }
        if std::mem::take(&mut self.steps) > self.wait {
            self.wait = 0;
        }
        self.since = 0;
        if in_ram.is_some() {
            (self.ram_for, self.chosen) = (in_ram, false);
        } else if self.fits(limits, self.slots, 0) {
            // Otherwise the limits have fallen since, by what another program took, and may rise again.
            let held = limits.held.saturating_sub(self.taken() + self.bytes(self.slots));
            let planned = limits.planned.saturating_sub(self.planned() + self.bytes(self.slots));
            self.uncounted += held.min(planned) + SPARE_BYTES / 2;
        }
        if !self.choose(limits, self.state, ram) {
            (self.slots, self.resident) = (None, false);
        }
        if !self.resident {
            self.wait = (2 * self.wait).clamp(1, MOST_STREAMED);
            self.lacked_with = self.state;
        }
        true
    }

    /// Has slots in fewer layers, so that `owed` bytes of RAM can be given back, as long as the model stays on the card with
    /// that. If it can't and that leaves less than `needed`, its layers are streamed, with no experts in RAM. False if nothing
    /// changes.
    pub(crate) fn give_back(
        &mut self,
        limits: ExpertLimits,
        state: u64,
        (owed, needed): (u64, u64),
        ram: impl FnMut(&[ExpertLayer]) -> bool,
    ) -> bool {
        let Some(now) = self.slots.filter(|_| self.resident && !self.in_file) else { return false };
        self.state = state;
        let (mut layers, mut given) = (now.layers, 0);
        // With fewer slots than usual only for what others have to have.
        for (slots, spare, asked) in [(self.fewest(), SPARE_BYTES, owed), (self.bare_least(), 0, needed)] {
            let stays = |layers| self.fits(limits, Some(SlotLayers { layers, slots }), spare);
            let least = (1..now.layers).find(|&layers| stays(layers)).unwrap_or(now.layers);
            while given < asked && layers > least {
                layers -= 1;
                given += self.layers[layers].bytes_in_ram();
            }
        }
        if given < needed {
            layers = 0;
        }
        if layers == now.layers {
            return false;
        }
        self.gave_back = self.gave_back.max(Some(now.layers));
        self.choose_fewer(limits, Some(layers), ram)
    }

    /// There's RAM again for the experts that gave theirs back: the next choice is as if they never had.
    pub(crate) fn take_back(&mut self) {
        (self.ram_for, self.chosen, self.gave_back) = (None, false, None);
    }

    /// The file can't be used now, as there is no RAM even for its small way. So the layers are streamed, and it's tried again as after
    /// any lack of memory.
    pub(crate) fn give_up_file(&mut self) {
        (self.slots, self.in_file, self.resident, self.steps) = (None, false, false, 0);
        (self.wait, self.lacked_with) = ((2 * self.wait).clamp(1, MOST_STREAMED), self.state);
    }

    /// How each layer keeps its experts: in these slots, or all on the card.
    pub(crate) fn kept(&self) -> Vec<(&ExpertLayer, Option<ExpertSlots>)> {
        let slots = |i, layer: &ExpertLayer| Some(layer.slots.with_count(self.slots?.of(i, layer.experts)?));
        self.layers.iter().enumerate().map(|(i, layer)| (layer, slots(i, layer))).collect()
    }

    /// What more the experts would leave free with the fewest slots, if `ram` bytes can be page-locked for them in all.
    pub(crate) fn can_leave(&self, ram: u64) -> u64 {
        if !self.resident {
            return 0;
        }
        self.bytes(self.slots).saturating_sub(self.fewest_bytes(ram))
    }

    /// What `whole`, which has all the experts, takes once a chat has grown until only the fewest are left on the card, with what a choice of
    /// slots leaves free and what isn't known yet. `ram` is what can be page-locked for the others.
    pub(crate) fn with_fewest(&self, whole: u64, ram: u64) -> u64 {
        whole.saturating_sub(self.bytes(None)) + self.fewest_bytes(ram) + SPARE_BYTES + BESIDE_BYTES
    }

    /// The experts with the fewest slots, in as many layers as `ram` bytes are enough for.
    fn fewest_bytes(&self, ram: u64) -> u64 {
        let now = self.slots.map_or(0, |s| s.layers);
        let in_ram = |layers| self.layers.iter().take(layers).map(ExpertLayer::bytes_in_ram).sum::<u64>();
        let all = self.layers.len();
        // From the file all of them, but only once that's where they are.
        let most = if self.in_file { all } else { self.ram_for.unwrap_or(all).max(now) };
        let layers = (now..=most).rev().find(|&layers| layers == now || self.in_file || in_ram(layers) <= ram).unwrap_or(now);
        self.bytes(Some(SlotLayers { layers, slots: self.fewest() }))
    }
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
    use crate::author::llm::AUTO_DRAFT_MIN_VRAM_HEADROOM_BYTES;
    use crate::author::{CheckpointWeightStore, Net};
    use crate::exec::check::verify_schedule;
    use crate::exec::graph::{DType, Moe, MoeKeys, OpGraph, Router, TensorDesc};
    use crate::exec::kernels::ExecTarget;
    use crate::exec::planner::{HardwareBudget, compile_plan_ladder_prepared, resident_step_bytes};
    use crate::toolkit::diffusion::f32_to_bf16_bits;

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
        mixture_of(DIM, WeightEncoding::F32)
    }

    pub(crate) fn mixture_of(dim: usize, router_encoding: WeightEncoding) -> Arc<CheckpointWeightStore> {
        let store = Arc::new(CheckpointWeightStore::new());
        insert_mixture_of(&store, "model", dim, router_encoding);
        store
    }

    pub(crate) fn insert_mixture(store: &CheckpointWeightStore, slot: &str) {
        insert_mixture_of(store, slot, DIM, WeightEncoding::F32);
    }

    fn insert_mixture_of(store: &CheckpointWeightStore, slot: &str, dim: usize, router_encoding: WeightEncoding) {
        let mut seed = 0x9e37_79b9_7f4a_7c15;
        let router = (0..EXPERTS * dim).map(|_| (noise(&mut seed) % 2001) as f32 / 1000.0 - 1.0);
        let router = if router_encoding == WeightEncoding::F32 {
            router.flat_map(f32::to_le_bytes).collect()
        } else {
            router.flat_map(|v| f32_to_bf16_bits(v).to_le_bytes()).collect()
        };
        store.insert_bytes(slot, "ffn_gate_inp.weight", vec![EXPERTS, dim], router_encoding, router).unwrap();
        // 0.002 and 0.001 in F16, at the block's scale fields.
        let (q4, q6) = ((WeightEncoding::GgmlQ4K, 144, &[0, 2][..]), (WeightEncoding::GgmlQ6K, 210, &[208][..]));
        for (name, (encoding, block, scales)) in [("gate", q4), ("up", q4), ("down", q6)] {
            let mut bytes: Vec<u8> = (0..EXPERTS * dim * block * dim / 256).map(|_| noise(&mut seed) as u8).collect();
            for b in bytes.chunks_exact_mut(block) {
                for &at in scales {
                    b[at..at + 2].copy_from_slice(&0x1419_u16.to_le_bytes());
                }
            }
            let key = format!("ffn_{name}_exps.weight");
            store.insert_bytes(slot, &key, vec![EXPERTS, dim, dim], encoding, bytes).unwrap();
        }
    }

    pub(crate) fn moe() -> Moe {
        moe_of(DIM)
    }

    fn moe_of(dim: usize) -> Moe {
        let keys = MoeKeys {
            router: "ffn_gate_inp".into(),
            expert_prefix: "experts".into(),
            shared_prefix: None,
            gate_proj: "ffn_gate_exps".into(),
            up_proj: "ffn_up_exps".into(),
            down_proj: "ffn_down_exps".into(),
            packed_experts: true,
            pick_bias: None,
        };
        Moe {
            experts: EXPERTS,
            top_k: TOP_K,
            shared: 0,
            hidden: dim,
            act: FfnAct::SwiGlu,
            router: Router::default(),
            keys,
        }
    }

    pub(crate) fn graph(store: &CheckpointWeightStore, tokens: usize) -> OpGraph {
        graph_of(store, tokens, DIM, DType::F32)
    }

    pub(crate) fn graph_of(store: &CheckpointWeightStore, tokens: usize, dim: usize, dtype: DType) -> OpGraph {
        let x = TensorDesc::contiguous(vec![1, tokens, dim], dtype);
        Net::record(&[("x", x)], store, |net, xs| net.moe("", xs[0], &moe_of(dim))).unwrap()
    }

    /// Two mixtures whose experts differ in size: the second has twice as wide ones.
    pub(crate) fn two_mixtures() -> Arc<CheckpointWeightStore> {
        let store = mixture();
        insert_mixture_of(&store, "wide", 2 * DIM, WeightEncoding::F32);
        store
    }

    /// `store` as [`two_mixtures`] makes it.
    pub(crate) fn graph_of_two(store: &CheckpointWeightStore, tokens: usize) -> OpGraph {
        let x = TensorDesc::contiguous(vec![1, tokens, DIM], DType::F32);
        fn both<'p>(net: &Net<'p>, x: crate::author::Value<'p>) -> crate::author::AuthorResult<crate::author::Value<'p>> {
            // Not one behind the other: random weights twice over make numbers that are too large.
            let (first, wide) = (net.moe("", x, &moe_of(DIM))?, net.concat(&[x, x], 2)?);
            net.concat(&[first, net.slot("wide")?.moe("", wide, &moe_of(2 * DIM))?], 2)
        }
        Net::record(&[("x", x)], store, |net, xs| both(net, xs[0])).unwrap()
    }

    #[test]
    fn the_plan_has_room_for_the_slots_and_not_for_all_experts() {
        let whole = graph(&mixture(), 1);
        let slots = whole.clone().with_expert_slots(SlotLayers::every(8)).unwrap();
        // 36,864 bytes each of gate and up, 53,760 of down, to the next multiple of lcm(16, 144, 210).
        let (table, stride) = (1536, 131_040);
        let (_, (room, ..)) = slots.expert_rooms().into_iter().next().unwrap();
        assert_eq!((room.parts, room.stride, room.room.bytes), ([36_864, 36_864, 53_760], stride, table + 8 * stride));
        assert_eq!(whole.pinned_weight_bytes - slots.pinned_weight_bytes, 64 * 127_488 - (table + 8 * stride));
        assert_ne!(whole.fingerprint, slots.fingerprint);
        let peak = |g: &OpGraph| {
            let plan = compile_plan_ladder_prepared(g, ExecTarget::Sm120, &budget(), |_, _| Ok(1 << 20))
                .unwrap()
                .primary()
                .unwrap()
                .clone();
            verify_schedule(g, &plan).unwrap();
            plan.peak_total_vram_bytes
        };
        assert!(peak(&slots) + (4 << 20) < peak(&whole));

        // What seems to fit has to fit for the planner too, or it refuses the step.
        let mut fit = ExpertFit::of(whole.expert_layers(), (0, 0));
        let ladder = compile_plan_ladder_prepared(&whole, ExecTarget::Sm120, &budget(), |_, _| Ok(1 << 20)).unwrap();
        fit.count(&whole, resident_step_bytes(&whole, &ladder).unwrap(), false);
        for (graph, slots) in [(&whole, None), (&slots, Some(SlotLayers::every(8)))] {
            let counted = fit.plan + fit.bytes(slots);
            assert!((peak(graph)..peak(graph) + (8 << 20)).contains(&counted), "{counted} for {}", peak(graph));
        }

        assert_eq!(whole.clone().with_expert_slots(SlotLayers::every(EXPERTS)).unwrap(), whole);
        assert_eq!(slots.with_all_experts(), whole);
        assert!(whole.with_expert_slots(SlotLayers::every(1)).is_err(), "a token uses two");
    }

    /// About `qwen4-35b-a3b` at 4 bits: 40 layers of 256 experts, 22.4 GiB with its other weights.
    fn qwen4() -> ExpertFit {
        const STRIDE: u64 = 1_905_120;
        let part = |key: &str| WeightRef::new("model", key, 256 * STRIDE / 3, WeightEncoding::GgmlQ4K);
        let weights = MoeExpertWeights { gate_proj: Some(part("gate")), up_proj: part("up"), down_proj: part("down") };
        let room = WeightRef::new("model", format!("up{ROOM}0"), table_bytes(256), WeightEncoding::GgmlQ4K);
        let slots = ExpertSlots { count: 0, parts: [STRIDE / 3; 3], stride: STRIDE, room };
        let layer = ExpertLayer { experts: 256, top_k: 8, weights, slots };
        let stays = BTreeMap::from([(("model".into(), "all but the experts".into()), 4 * GIB)]);
        let step = [200 << 20, 0, 60 << 20, 0];
        let copied = vec![u64::MAX; 40];
        let plan = 4 * GIB + (260 << 20);
        let layers = vec![layer; 40];
        ExpertFit { stays, step, plan, steps: 1, copied, within_answer: true, loaded: true, ..ExpertFit::of(layers, (0, 0)) }
    }
    const GIB: u64 = 1 << 30;
    /// All experts of a layer.
    const LAYER: u64 = 256 * 1_905_120;

    /// A card of this size of which plans may use all.
    fn card_of(held: u64) -> ExpertLimits {
        ExpertLimits { held, planned: held }
    }

    /// Page-locked RAM for the experts of so many layers.
    fn ram_for(layers: usize) -> impl FnMut(&[ExpertLayer]) -> bool {
        move |of| of.len() <= layers
    }

    /// Where RAM can't be page-locked for the fewest layers that do. Not where the card is what's too small.
    #[test]
    fn experts_that_ram_has_no_room_for_are_read_from_the_file() {
        let from_file = |card: u64, ram| {
            let mut fit = ExpertFit { can_read_file: true, ..qwen4() };
            fit.choose(card_of(card), GIB / 4, ram_for(ram));
            (fit.slots.map(|s| (s.layers, s.slots)), fit.in_file, fit.resident)
        };
        assert_eq!(from_file(13 * GIB / 2, 40), (Some((40, 26)), false, true), "locked RAM is faster");
        assert_eq!(from_file(13 * GIB / 2, 39), (Some((39, 16)), false, true), "with fewer slots, too");
        assert_eq!(from_file(13 * GIB / 2, 30), (Some((40, 26)), true, true));
        assert_eq!(from_file(15 * GIB, 30), (Some((30, 101)), false, true), "fewer layers do, too");
        assert_eq!(from_file(15 * GIB, 0), (Some((37, 128)), true, true));
        assert_eq!(from_file(6 * GIB, 0), (Some((40, 16)), true, true), "a card without room for a tenth");
        assert_eq!(from_file(5 * GIB, 0), (None, false, false), "nor for what two tokens pick");
        let mut fit = ExpertFit { can_read_file: true, ..qwen4() };
        fit.choose(card_of(15 * GIB), GIB / 4, ram_for(0));
        assert!(fit.can_leave(0) > 5 * GIB, "from the file each layer can have the fewest slots");
    }

    /// While experts are locked in RAM nothing goes by the file, or what can leave the card for a draft head would grow with it, and an answer
    /// would be drafted that wasn't before.
    #[test]
    fn with_locked_experts_all_is_as_if_there_were_no_file() {
        let mut compared = 0;
        for (card, ram, reads) in (10..=48).flat_map(|half| (0..=40).flat_map(move |ram| [Reads::Words, Reads::Prompt, Reads::Piece { first: true }].map(|reads| (half * GIB / 2, ram, reads)))) {
            let chosen = |can_read_file| {
                let mut fit = ExpertFit { can_read_file, reads, ..qwen4() };
                let mut seen = Vec::new();
                for state in [GIB / 4, 2 * GIB, GIB / 4] {
                    let changed = fit.choose(card_of(card), state, ram_for(ram));
                    let bytes = ram as u64 * fit.layers[0].bytes_in_ram();
                    seen.push((changed, fit.slots, fit.resident, fit.can_leave(bytes), fit.can_leave(u64::MAX)));
                    fit.steps += MOST_STREAMED;
                }
                (seen, fit.in_file)
            };
            let (without, _) = chosen(false);
            if ram > 0 && without.iter().all(|(_, _, resident, ..)| *resident) {
                assert_eq!(chosen(true), (without, false), "{card} bytes of the card, RAM for {ram} layers, {reads:?}");
                compared += 1;
            }
        }
        assert!(compared > 1000, "{compared}");

        // 37 layers locked with 26 slots, and RAM for no more: the other three can't leave.
        let slots = Some(SlotLayers { layers: 37, slots: 26 });
        let fit = ExpertFit { can_read_file: true, resident: true, slots, ..qwen4() };
        assert_eq!(fit.can_leave(37 * fit.layers[0].bytes_in_ram()), 0);
        assert!(fit.can_leave(40 * fit.layers[0].bytes_in_ram()) > GIB);
    }

    /// Locking them would hold up an answer, so a choice made anew asks for no RAM: neither when a chat has grown, nor when it's short again.
    #[test]
    fn experts_from_the_file_stay_there() {
        let (mut fit, card) = (ExpertFit { can_read_file: true, ..qwen4() }, card_of(15 * GIB));
        assert!(fit.choose(card, GIB / 4, ram_for(0)));
        for state in [3 * GIB, GIB / 4] {
            assert!(fit.choose(card, state, |_| panic!("asked for RAM")), "{state} bytes");
            assert!(fit.in_file && fit.resident);
        }
        // Nor after a long prompt, read with the layers streamed as the card has no room for a tenth.
        fit.reads = Reads::Piece { first: true };
        assert!(fit.choose(card_of(6 * GIB), GIB / 4, |_| panic!("asked for RAM")));
        assert!(fit.slots.is_none() && !fit.resident);
        (fit.reads, fit.steps) = (Reads::Words, MOST_STREAMED);
        fit.prompt_is_read();
        assert!(fit.choose(card_of(6 * GIB), GIB / 4, |_| panic!("asked for RAM")));
        assert_eq!((fit.slots, fit.in_file, fit.resident), (Some(SlotLayers { layers: 40, slots: 16 }), true, true));
    }

    /// Other programs take the RAM of the experts: they go on from the file, in as many slots. That is a change, or the RAM would stay
    /// locked. And they return.
    #[test]
    fn experts_go_on_from_the_file_when_they_give_their_ram_back() {
        let (mut fit, card, state) = (ExpertFit { can_read_file: true, ..qwen4() }, card_of(13 * GIB / 2), GIB / 4);
        assert!(fit.choose(card, state, ram_for(40)));
        let (slots, layer) = (fit.slots, fit.layers[0].bytes_in_ram());
        assert!(fit.give_back(card, state, (40 * layer, 40 * layer), ram_for(40)));
        assert_eq!((fit.slots, fit.in_file, fit.resident), (slots, true, true));
        assert!(!fit.give_back(card, state, (layer, layer), ram_for(40)), "nothing more to give");
        assert!(!fit.choose(card, state, ram_for(40)), "it stays so by itself");
        fit.take_back();
        assert!(fit.choose(card, state, ram_for(40)));
        assert_eq!((fit.slots, fit.in_file), (slots, false));
    }

    #[test]
    fn without_ram_even_for_the_way_from_the_file_layers_are_streamed() {
        let (mut fit, card) = (ExpertFit { can_read_file: true, ..qwen4() }, card_of(13 * GIB / 2));
        assert!(fit.choose(card, GIB / 4, ram_for(0)));
        fit.give_up_file();
        assert_eq!((fit.slots, fit.in_file, fit.resident), (None, false, false));
        assert!(!fit.choose(card, GIB / 4, ram_for(0)), "not at once");
        fit.steps = MOST_STREAMED;
        assert!(fit.choose(card, GIB / 4, ram_for(0)));
        assert!(fit.in_file && fit.resident, "later");
    }

    /// The copy kernel's table names the first pieces instead of the experts, with the slots as they were planned.
    #[test]
    fn the_small_table_takes_the_experts_one_behind_the_other() {
        let mut table = vec![-1i32; HEADER + LISTS * EXPERTS];
        table[COPIES] = 3;
        table[HEADER + PLANNED * EXPERTS..][..3].copy_from_slice(&[41, 7, 12]);
        table[HEADER + (PLANNED + 1) * EXPERTS..][..3].copy_from_slice(&[5, 0, 2]);
        let mut small = vec![0i32; SMALL_TABLE];
        assert_eq!(lacked(&table, EXPERTS, &mut small), [41, 7, 12]);
        assert_eq!(small[COPIES], 3);
        assert_eq!(small[HEADER + PLANNED * MOST_LACKED..][..3], [0, 1, 2]);
        assert_eq!(small[HEADER + (PLANNED + 1) * MOST_LACKED..][..3], [5, 0, 2]);
        table[COPIES] = 0;
        assert!(lacked(&table, EXPERTS, &mut small).is_empty() && small[COPIES] == 0);
    }

    #[test]
    fn as_many_experts_stay_as_fit() {
        let chosen = |limits: ExpertLimits, state, ram| {
            let mut fit = qwen4();
            fit.choose(limits, state, ram_for(ram));
            let held = limits.held.saturating_sub(4 * GIB + (260 << 20) + state + fit.bytes(fit.slots));
            let planned = limits.planned.saturating_sub(4 * GIB + (260 << 20) + fit.bytes(fit.slots));
            let left = held.min(planned + SPARE_BYTES - SPARE_BYTES_WITH_ALL);
            let few = fit.slots.is_some_and(|s| s.slots <= fit.fewest());
            let spare = if few { 0..SPARE_BYTES } else { SPARE_BYTES..SPARE_BYTES + (240 << 20) };
            assert!(fit.slots.is_none() || spare.contains(&left), "{left} left");
            assert_eq!(fit.kept().iter().filter(|(_, slots)| slots.is_some()).count(), fit.slots.map_or(0, |s| s.layers));
            fit.slots.map(|s| (s.layers, s.slots))
        };
        assert_eq!(chosen(card_of(32 * GIB), GIB, 40), None, "everything fits");
        assert_eq!(chosen(card_of(23 * GIB), GIB / 4, 40), None, "everything fits, but for a long chat");
        assert_eq!(chosen(card_of(23 * GIB), GIB / 2, 40), Some((3, 128)), "three layers make room for it");
        assert_eq!(chosen(card_of(15 * GIB), GIB / 4, 40), Some((37, 128)));
        assert_eq!(chosen(card_of(15 * GIB), 4 * GIB, 40), Some((40, 86)), "a chat's state goes before experts");
        assert_eq!(chosen(card_of(13 * GIB / 2), GIB / 4, 40), Some((40, 26)), "a tenth, with nothing to spare");
        assert_eq!(chosen(card_of(6 * GIB), GIB / 4, 40), Some((40, 16)), "not even a tenth fits: what two tokens pick");
        assert_eq!(chosen(card_of(11 * GIB / 2), GIB / 4, 40), None, "nor that: layers are streamed");
        assert_eq!(chosen(card_of(15 * GIB), GIB / 4, 30), Some((30, 101)), "RAM for the experts of 30 layers");
        assert_eq!(chosen(card_of(15 * GIB), GIB / 4, 0), None, "no page-locked RAM");
    }

    const MIB: u64 = 1 << 20;

    /// The model on a 6 GB card, by the sizes of a run on 28 December (`qwen4-35b-a3b`), before its first step.
    fn on_six_gb() -> ExpertFit {
        let mut fit = qwen4();
        (fit.step, fit.plan, fit.steps, fit.within_answer) = ([0; 4], 0, 0, false);
        fit.stays.insert(("model".into(), "all but the experts".into()), 2_350 * MIB);
        fit
    }

    const SIX_GB: ExpertLimits = ExpertLimits { held: 5_000 * MIB, planned: 5_208 * MIB };

    /// A step there with an arena of `step` MiB, beside a chat of `state` MiB: the slots of each layer after it, and whether the
    /// experts are on the card.
    fn step_there(fit: &mut ExpertFit, graph: &OpGraph, step: u64, reads: Reads, state: u64) -> (Option<usize>, bool) {
        step_on(SIX_GB, fit, graph, step, reads, state)
    }

    fn step_on(limits: ExpertLimits, fit: &mut ExpertFit, graph: &OpGraph, step: u64, reads: Reads, state: u64) -> (Option<usize>, bool) {
        fit.steps += 1;
        fit.reads = reads;
        if reads == Reads::Words {
            fit.prompt_is_read();
        }
        if !fit.has_counted(&graph.fingerprint) {
            let stays = std::mem::take(&mut fit.stays);
            fit.count(graph, [step * MIB, 0, 0, 0], false);
            (fit.stays, fit.plan, fit.prompt.plan) = (stays, 0, 0);
        }
        fit.choose(limits, state * MIB, ram_for(40));
        (fit.slots.map(|slots| slots.slots), fit.resident)
    }

    /// So many words later, when it's asked whether experts come back. The slots have copied enough by then.
    fn words_later(fit: &mut ExpertFit) {
        (fit.within_answer, fit.copied, fit.steps) = (true, vec![u64::MAX; 40], fit.steps + FIRST_ASKED);
    }

    /// A short question, one about a text of 27,675 tokens, and a short one again. Before cr-748 every token after the text was
    /// read copied all layers, 1 a second instead of 70.
    #[test]
    fn one_long_prompt_slows_down_no_later_token() {
        let [short, piece, word] = [3, 4, 1].map(|tokens| graph(&mixture(), tokens));
        let mut fit = on_six_gb();
        assert_eq!(step_there(&mut fit, &short, 60, Reads::Prompt, 250), (Some(26), true));
        assert_eq!(step_there(&mut fit, &word, 20, Reads::Words, 250), (Some(26), true));
        assert_eq!(step_there(&mut fit, &piece, 900, Reads::Piece { first: true }, 800), (None, false), "the text is read with the layers streamed");
        assert_eq!(step_there(&mut fit, &word, 20, Reads::Words, 800), (Some(17), true), "and answered with little more than two tokens pick");
        assert_eq!(step_there(&mut fit, &short, 60, Reads::Prompt, 250), (Some(17), true), "nothing holds up a first word");
        words_later(&mut fit);
        assert_eq!(step_there(&mut fit, &word, 20, Reads::Words, 250), (Some(26), true), "a short chat gets its tenth back");
    }

    /// A long text on a card with 7.65 GiB free, where 16 slots have room beside its pieces and a tenth hasn't. Read with them it
    /// took 128 s instead of 49, and the experts went back and forth (28 December).
    #[test]
    fn a_long_prompt_is_read_in_one_way_and_not_with_a_few_slots() {
        const EIGHT_GB: ExpertLimits = ExpertLimits { held: 6_757 * MIB, planned: 7_344 * MIB };
        let [short, piece, last, word] = [3, 4, 2, 1].map(|tokens| graph(&mixture(), tokens));
        let mut fit = on_six_gb();
        for chat in [2_800, 2_900] {
            let mut read = |graph, step, reads, state| step_on(EIGHT_GB, &mut fit, graph, step, reads, state);
            assert_eq!(read(&piece, 400, Reads::Piece { first: true }, chat), (None, false));
            assert_eq!(read(&piece, 400, Reads::Piece { first: false }, chat), (None, false));
            assert_eq!(read(&last, 200, Reads::Piece { first: false }, 500), (None, false), "also with room for a tenth by now");
            let (slots, resident) = read(&word, 20, Reads::Words, chat);
            assert!(resident && slots.is_some_and(|slots| (16..26).contains(&slots)), "{slots:?} for the answer");
            assert_eq!(read(&short, 60, Reads::Prompt, chat), (slots, true), "nothing holds up a short question's first word");
        }
    }

    /// Fails if a step that lacked memory once costs experts until the model is unloaded.
    #[test]
    fn a_tenth_comes_back_after_a_prompts_step_lacked_memory_once() {
        let [short, word] = [3, 1].map(|tokens| graph(&mixture(), tokens));
        let mut fit = on_six_gb();
        assert_eq!(step_there(&mut fit, &short, 60, Reads::Prompt, 250), (Some(26), true));
        assert!(fit.choose_fewer(SIX_GB, None, ram_for(40)));
        assert_eq!((fit.slots.map(|slots| slots.slots), fit.resident), (Some(16), true));
        let asked = (0..10).take_while(|_| {
            words_later(&mut fit);
            step_there(&mut fit, &word, 20, Reads::Words, 250) != (Some(26), true)
        });
        assert!(asked.count() < 4);
    }

    /// The planner keeps back up to 1.5 GiB of the card. Without its limit all experts would seem to fit, and every plan
    /// would be refused.
    #[test]
    fn the_experts_fit_what_the_planner_lets_a_step_take() {
        let limits = ExpertLimits { held: 24 * GIB, planned: 22 * GIB + GIB / 2 };
        let mut fit = qwen4();
        assert!(fit.choose(limits, GIB / 4, ram_for(40)));
        let slots = fit.slots.unwrap();
        assert!(slots.layers < 10 && fit.plan + fit.bytes(fit.slots) <= limits.planned, "{slots:?}");
        assert!(!fit.choose(limits, GIB, ram_for(0)), "the planner doesn't count what a chat keeps");
        // Another request is given less.
        let less = ExpertLimits { planned: 20 * GIB, ..limits };
        assert!(fit.choose(less, GIB, ram_for(40)) && fit.plan + fit.bytes(fit.slots) <= less.planned);
    }

    #[test]
    fn slots_change_only_when_they_have_to() {
        let (mut fit, card) = (qwen4(), card_of(23 * GIB));
        assert!(!fit.choose(card, GIB / 4, |_| unreachable!()));
        // The chat grows, and shorter ones have their turns.
        for state in [GIB / 3, 0, GIB / 4] {
            assert!(!fit.choose(card, state, |_| unreachable!()), "{state}");
        }
        assert!(fit.choose(card, 5 * GIB / 8, |of| of.len() == 3));
        assert!(!fit.choose(card, GIB, |_| unreachable!()));
        assert!(fit.choose(card, 5 * GIB / 4, |of| of.len() == 6));
        assert_eq!(fit.slots, Some(SlotLayers { layers: 6, slots: 128 }));
        // Then a short one: all experts come back, and stay while both take turns, until the long one needs the room.
        assert!(!fit.choose(card, 3 * GIB / 4, |_| unreachable!()));
        assert!(fit.choose(card, GIB / 4, |_| unreachable!()) && fit.slots.is_none());
        assert!(!fit.choose(card, GIB / 3, |_| unreachable!()));
        assert!(fit.choose(card, 5 * GIB / 4, |of| of.len() == 6));

        // The draft head comes, then another program.
        fit.stays.insert(("model".into(), "head".into()), GIB);
        assert!(fit.choose(card, GIB, ram_for(40)));
        let left = fit.can_leave(32 * GIB);
        assert!(fit.can_leave(8 * GIB) < left);
        assert!(fit.choose_fewer(card, None, ram_for(40)) && fit.can_leave(32 * GIB) < left);
        while fit.choose_fewer(card, None, ram_for(40)) {}
        assert_eq!((fit.slots, fit.resident), (None, false), "in the end layers are streamed");
    }

    /// Fails if experts come back for a few short answers, or if what other slots copied counts for them.
    #[test]
    fn experts_come_back_from_slots_once_that_is_worth_it() {
        let (mut fit, card, long, short) = (qwen4(), card_of(23 * GIB), 3 * GIB, 3 * GIB / 2);
        let [few, many] = [short, long].map(|state| {
            assert!(fit.choose(card, state, ram_for(40)));
            fit.slots.unwrap()
        });
        assert!(0 < few.layers && few.layers < many.layers);
        // Each of the others is loaded whole, and leaves again.
        let takes = 2 * MOVES_COST * (many.layers - few.layers) as u64 * fit.layers[0].bytes(None);
        let free = card.held + long - short - fit.taken() - fit.bytes(Some(few));
        // Before a first word, for a saved chat that would have to leave too, and then not for either.
        for (within_answer, idle, copied, slots) in
            [(false, 0, u64::MAX, many), (true, free + 1, takes, many), (true, free, takes - 1, many), (true, free, takes, few)]
        {
            (fit.within_answer, fit.idle) = (within_answer, idle);
            fit.copied[few.layers..many.layers].fill(0);
            fit.copied[few.layers] = copied;
            assert_eq!(fit.choose(card, short, ram_for(40)), slots == few);
            assert_eq!(fit.slots, Some(slots));
        }
        // Asked again within an answer, but not at every step.
        let asked = (0..2_000).filter(|_| {
            fit.steps += 1;
            fit.is_due() && !fit.can_come_back(card, short)
        });
        assert_eq!(asked.count(), 7);
    }

    /// What the driver takes once the model runs was gone from the room for the chat, so the second question needed another choice.
    #[test]
    fn the_first_choice_counts_what_the_driver_takes_later() {
        let (mut fit, card, state) = (ExpertFit { loaded: false, ..qwen4() }, card_of(20 * GIB), GIB / 2);
        assert!(fit.choose(card, state, ram_for(40)));
        let first = fit.slots.unwrap();
        assert!((1..40).contains(&first.layers), "{first:?}");
        fit.loaded = true;
        let running = ExpertLimits { held: card.held - BESIDE_BYTES, ..card };
        assert!(!fit.choose(running, state + (200 << 20), ram_for(40)), "{:?}", fit.slots);
    }

    /// Fails if a chat that grows by as much with each question needs more layers with slots at two in a row.
    #[test]
    fn a_choice_leaves_room_for_the_next_question() {
        let (mut fit, card, more) = (qwen4(), card_of(22 * GIB), 700 << 20);
        fit.grows = more;
        let layers = (1..=8).map(|question| {
            fit.choose(card, question * more, ram_for(40));
            fit.slots.unwrap().layers
        });
        let layers = layers.collect::<Vec<_>>();
        assert!(layers[0] < layers[7] && layers[7] < 40, "{layers:?}");
        assert!(layers.windows(3).all(|three| three[0] == three[1] || three[1] == three[2]), "{layers:?}");
    }

    /// A short chat after a long one brought all experts back before its first word, for what the slots had copied while the long one was
    /// read, and the next question in the long one moved them out again: 2.3 and 1.4 s (`qwen4-35b-a3b`, 24 GB).
    #[test]
    fn what_slots_copy_for_a_long_chat_brings_no_experts_back() {
        let (mut fit, card, long, short) = (qwen4(), card_of(23 * GIB), 3 * GIB, 3 * GIB / 2);
        let [few, many] = [short, long].map(|state| {
            assert!(fit.choose(card, state, ram_for(40)));
            fit.slots.unwrap()
        });
        let takes = 2 * MOVES_COST * (many.layers - few.layers) as u64 * fit.layers[0].bytes(None);
        let mut have = vec![0; 40];
        // Each time as much as would bring them back, or for the short chat one byte less.
        for (state, copies, back) in
            [(long, takes, false), (short, takes - 1, false), (long, takes, false), (short, takes - 1, false), (short, 1, true)]
        {
            let mut ask = |have: &[u64]| {
                if fit.can_come_back(card, state) {
                    fit.count_copies(have.to_vec(), 0);
                }
                fit.choose(card, state, ram_for(40))
            };
            assert!(!ask(&have));
            have[few.layers] += copies;
            assert_eq!(ask(&have), back);
        }
        assert_eq!(fit.slots, Some(few));
    }

    /// Fails if a passing shortage costs experts, or the draft head, for as long as the model is loaded.
    #[test]
    fn experts_come_back_after_another_program_had_the_room() {
        // As `DraftPolicy::Auto` chooses: experts can make the room that isn't free.
        let drafts = |fit: &ExpertFit, card: ExpertLimits| {
            let free = card.held.saturating_sub(fit.taken() + fit.bytes(fit.slots));
            assert!(free < AUTO_DRAFT_MIN_VRAM_HEADROOM_BYTES);
            free + fit.can_leave(32 * GIB) >= AUTO_DRAFT_MIN_VRAM_HEADROOM_BYTES
        };
        for all in [true, false] {
            let (mut fit, card, state) = (qwen4(), card_of(if all { 23 } else { 21 } * GIB), GIB / 4);
            fit.choose(card, state, ram_for(40));
            let before = fit.slots;
            assert!(before.is_none() == all && drafts(&fit, card));
            for (less, some) in [(17 * GIB, true), (5 * GIB, false)] {
                assert!(fit.choose_fewer(card_of(less), None, ram_for(40)));
                assert!(fit.slots.is_some() == some && fit.resident == some);
                assert!(some || !drafts(&fit, card_of(less)), "streamed layers have no experts to give");
                assert!(!fit.choose(card, state, |_| unreachable!()), "not within the step that lacked memory");
                fit.steps += 1;
                fit.choose(card, state, ram_for(40));
                assert_eq!((fit.slots, fit.resident), (before, true), "{less}");
                assert!(drafts(&fit, card), "{less}");
            }
        }
    }

    /// Fails if a step that lacked memory once leaves the layers streamed for as long as the model is loaded, or if one that
    /// always lacks it is tried again every few steps.
    #[test]
    fn experts_come_back_after_a_step_lacked_memory() {
        let (mut fit, card, state) = (qwen4(), card_of(13 * GIB / 2), GIB / 4);
        assert!(fit.choose(card, state, ram_for(40)));
        let streams = |fit: &mut ExpertFit| {
            while fit.choose_fewer(card, None, ram_for(40)) {}
            let streamed = (0..10_000).take_while(|_| {
                fit.steps += 1;
                fit.choose(card, state, ram_for(40));
                !fit.resident
            });
            streamed.count()
        };
        let each_time: Vec<_> = (0..8).map(|_| streams(&mut fit)).collect();
        assert!(each_time[0] <= 3 && (MOST_STREAMED - 1..80).contains(&(each_time[7] as u64)), "{each_time:?}");
        assert!(each_time.windows(2).all(|two| two[1] <= 2 * two[0] + 3), "{each_time:?}");
        fit.steps += 1_000;
        assert_eq!(streams(&mut fit), each_time[0], "it worked for long, so this is another lack");

        // From 15 GiB it takes several attempts until layers are streamed.
        let (mut fit, card) = (qwen4(), card_of(15 * GIB));
        for _ in 0..3 {
            fit.steps = 1_000;
            fit.choose(card, state, ram_for(40));
            fit.steps = 1_000;
            let attempts = (0..100).take_while(|_| fit.choose_fewer(card, None, ram_for(40))).count();
            assert!(attempts > 1 && fit.wait == 1, "{attempts} attempts, then {} steps", fit.wait);
        }
    }

    /// More is free while layers are streamed than with slots on the card. Fails if a chat that needs an amount between the
    /// two gets its experts back and loses them at every step, or if a short chat after it has to wait as well.
    #[test]
    fn experts_that_leave_at_once_are_tried_ever_more_rarely() {
        let (mut fit, state) = (qwen4(), GIB);
        let (streamed, with_slots) = (card_of(29 * GIB / 4), card_of(25 * GIB / 4));
        assert!(fit.choose(streamed, state, ram_for(40)));
        let mut tried = 0;
        for _ in 0..1_000 {
            fit.steps += 1;
            fit.choose(streamed, state, ram_for(40));
            if fit.resident {
                assert!(fit.choose_fewer(with_slots, None, ram_for(40)) && !fit.resident);
                assert!(!fit.choose(streamed, state, |_| unreachable!()));
                tried += 1;
            }
        }
        assert!((7..25).contains(&tried), "{tried}");
        while !fit.resident {
            fit.steps += 1;
            fit.choose(streamed, state, ram_for(40));
        }
        assert!(fit.choose_fewer(with_slots, None, ram_for(40)));
        fit.steps += 1;
        assert!(!fit.choose(streamed, state, |_| unreachable!()));
        assert!(fit.choose(streamed, GIB / 4, ram_for(40)) && fit.resident);
    }

    /// At the limit that a chat gets, a choice still finds room for the fewest experts.
    #[test]
    fn a_chat_can_grow_until_the_fewest_experts_are_left() {
        let card = card_of(26 * GIB);
        let with_head = || {
            let mut fit = qwen4();
            fit.stays.insert(("model".into(), "head".into()), GIB);
            fit
        };
        let most = card.held - with_head().with_fewest(with_head().taken() + with_head().bytes(None), 32 * GIB);
        assert!((17 * GIB..19 * GIB).contains(&most), "{most}");
        let limits = ExpertLimits { held: card.held - BESIDE_BYTES, ..card };
        for (state, stay) in [(most, true), (most + SPARE_BYTES, true), (most + SPARE_BYTES + 1, false)] {
            let mut fit = with_head();
            fit.choose(limits, state, ram_for(40));
            assert_eq!(fit.resident && !fit.has_too_few(), stay, "with {state} for the chat; otherwise it has fewer than a tenth");
        }
    }

    /// `ram` says there is enough, and then it can't be page-locked. The same choice again would fail for ever.
    #[test]
    fn layers_without_ram_for_their_experts_are_streamed() {
        let (mut fit, card) = (qwen4(), card_of(15 * GIB));
        assert!(fit.choose(card, GIB / 4, ram_for(40)));
        assert!(fit.choose_fewer(card, Some(30), ram_for(40)), "30 layers' were locked");
        assert_eq!(fit.slots, Some(SlotLayers { layers: 30, slots: 101 }));
        assert!(!fit.choose(card, GIB / 4, |_| unreachable!()));
        assert!(fit.choose_fewer(card, Some(0), ram_for(40)));
        assert_eq!((fit.slots, fit.resident), (None, false));
        assert!(!fit.choose(card, GIB / 3, |_| unreachable!()), "and not asked for with every chat that grows");
        assert!(!fit.choose_fewer(card, Some(0), ram_for(40)));
    }

    #[test]
    fn ram_that_other_programs_need_is_given_back_and_later_taken_again() {
        let (mut fit, card, state) = (qwen4(), card_of(15 * GIB), GIB / 4);
        let layer = fit.layers[0].bytes_in_ram();
        assert!(fit.choose(card, state, ram_for(40)));
        let all = fit.slots.unwrap();
        assert!(fit.give_back(card, state, (2 * layer - 1, 0), ram_for(40)));
        assert_eq!(fit.slots.unwrap().layers, all.layers - 2);
        // Many times slower only if others have to have more than the model can do without on the card.
        assert!(fit.give_back(card, state, (40 * layer, layer), ram_for(40)));
        assert!(fit.resident && fit.fits(card, fit.slots, 0));
        assert!(!fit.give_back(card, state, (40 * layer, 0), ram_for(40)));
        let usual = fit.slots.unwrap();
        assert!(fit.give_back(card, state, (40 * layer, layer), ram_for(40)));
        assert!(fit.resident && fit.slots.unwrap().layers < usual.layers, "{:?} after {usual:?}", fit.slots);
        while fit.resident {
            assert!(fit.give_back(card, state, (40 * layer, layer), ram_for(40)));
        }
        assert_eq!(fit.slots, None);
        fit.take_back();
        assert!(fit.choose(card, state, ram_for(40)));
        assert_eq!(fit.slots, Some(all));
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
