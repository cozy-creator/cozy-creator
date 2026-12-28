//! The current plan's pinned weights and the bounded multi-plan CUDA Graph capture cache for
//! [`super::LiveExecBackend`] (`cr-434` §6).

use std::collections::{BTreeMap, BTreeSet};

#[cfg(any(feature = "cuda", test))]
use crate::exec::graph::{GraphFingerprint, ValId};
#[cfg(any(feature = "cuda", test))]
use crate::engine::GraphSlotLease;

/// Default cap on live captured CUDA Graphs cached per [`super::LiveExecBackend`]: as many as there
/// are plans.
#[cfg(any(feature = "cuda", test))]
pub(super) const DEFAULT_MAX_CAPTURED_PLANS: usize = crate::exec::executor::DEFAULT_COMPILED_PLAN_CACHE_CAP;

/// Canonical `(slot, key)` identifier for a pinned weight tensor.
pub(super) type WeightKey = (String, String);

/// Only compared during one eviction while all original allocations are alive.
/// An independently owned buffer has no siblings to retire.
pub(super) trait PinnedAllocation {
    fn owners(&self) -> usize {
        1
    }
    fn shared_owner(&self) -> Option<usize> {
        None
    }
}

impl PinnedAllocation for Vec<u8> {}

#[cfg(any(feature = "cuda", test))]
impl<T> PinnedAllocation for std::sync::Arc<T> {
    fn owners(&self) -> usize {
        Self::strong_count(self)
    }
    fn shared_owner(&self) -> Option<usize> {
        (Self::strong_count(self) > 1).then(|| Self::as_ptr(self) as usize)
    }
}

pub(super) struct PinnedEntry<V> {
    pub(super) buf: V,
    pub(super) bytes: u64,
    /// The last step prepared that reads it, counted by the cache.
    last_read: u64,
}

/// Pinned resident weights. Those of earlier plans stay while the next one fits beside them, or, without
/// `retain_pinned_within_budget`, leave with their plan (#5331).
pub(super) struct PinnedWeightCache<V> {
    entries: BTreeMap<WeightKey, PinnedEntry<V>>,
    total_bytes: u64,
    steps: u64,
    models: BTreeMap<String, ModelReads>,
    /// When those that left were last read, as long as [`ModelReads::again`] can learn from it.
    left: BTreeMap<WeightKey, u64>,
    /// The last step of the model that a draft head writes for.
    target_step: Option<u64>,
}

/// Whether a weight belongs to a model that `plan` reads, without being named there.
fn beside<W>(plan: &BTreeMap<WeightKey, W>) -> impl Fn(&WeightKey) -> bool {
    let slots: BTreeSet<&str> = plan.keys().map(|(slot, _)| slot.as_str()).collect();
    move |key| slots.contains(key.0.as_str()) && !plan.contains_key(key)
}

/// When a model's weights (those of a slot) were read.
#[derive(Default)]
struct ModelReads {
    /// The last step prepared that reads any of them, and the one before.
    last: u64,
    before: u64,
    /// The newest step whose weights were read again since, with others in between, so a round after it. Weights that
    /// weren't read since before it have been passed over.
    again: u64,
}

impl<V: PinnedAllocation> Default for PinnedWeightCache<V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V: PinnedAllocation> PinnedWeightCache<V> {
    pub(super) fn new() -> Self {
        Self { entries: BTreeMap::new(), total_bytes: 0, steps: 0, models: BTreeMap::new(), left: BTreeMap::new(), target_step: None }
    }

    #[inline] pub(super) fn len(&self) -> usize { self.entries.len() }
    #[inline] pub(super) fn total_bytes(&self) -> u64 { self.total_bytes }

    #[inline] pub(super) fn contains_key(&self, key: &WeightKey) -> bool { self.entries.contains_key(key) }
    #[inline] pub(super) fn get(&self, key: &WeightKey) -> Option<&V> { self.entries.get(key).map(|e| &e.buf) }

    #[cfg(feature = "cuda")]
    pub(super) fn iter(&self) -> impl Iterator<Item = (&WeightKey, &V)> {
        self.entries.iter().map(|(key, e)| (key, &e.buf))
    }

    #[cfg(feature = "cuda")]
    pub(super) fn keys_any(&self, mut pred: impl FnMut(&WeightKey) -> bool) -> bool {
        self.entries.keys().any(|k| pred(k))
    }

    /// Bytes of the weights that `plan` doesn't name, of the models it reads.
    pub(super) fn bytes_beside<W>(&self, plan: &BTreeMap<WeightKey, W>) -> u64 {
        let beside = beside(plan);
        self.entries.iter().filter(|(key, _)| beside(key)).map(|(_, e)| e.bytes).sum()
    }

    /// Whether a weight that `plan` doesn't name is one that its model's steps read last: what an answer reads, but not the
    /// encoder of a picture before it. All of them, if none was read.
    fn read_beside<'a, W>(&'a self, plan: &'a BTreeMap<WeightKey, W>) -> impl Fn(&WeightKey) -> bool + 'a {
        let beside = beside(plan);
        let last = self.entries.iter().filter(|(key, _)| beside(key)).map(|(_, entry)| entry.last_read).max();
        let last = last.map(|last| self.target_step.map_or(last, |step| last.min(step)));
        move |key| beside(key) && self.entries.get(key).is_some_and(|entry| Some(entry.last_read) >= last)
    }

    /// Bytes of the weights that `plan` leaves room for, as the model's next steps read them.
    pub(super) fn bytes_read_beside<W>(&self, plan: &BTreeMap<WeightKey, W>) -> u64 {
        let beside = self.read_beside(plan);
        self.entries.iter().filter(|(key, _)| beside(key)).map(|(_, entry)| entry.bytes).sum()
    }

    pub(super) fn insert(&mut self, key: WeightKey, buf: V, bytes: u64) {
        if self.entries.contains_key(&key) {
            self.retain(|old| old != &key);
        }
        self.entries.insert(key, PinnedEntry { buf, bytes, last_read: self.steps });
        self.total_bytes = self.total_bytes.saturating_add(bytes);
    }

    /// A step is being prepared, which names the weights it reads with [`Self::read`].
    pub(super) fn begin_step(&mut self) {
        self.steps += 1;
    }

    /// Notes that the step reads this weight. Says whether it is here.
    pub(super) fn read(&mut self, key: &WeightKey) -> bool {
        if !self.models.contains_key(&key.0) {
            self.models.insert(key.0.clone(), ModelReads::default());
        }
        let model = self.models.get_mut(&key.0).expect("inserted above");
        if model.last < self.steps {
            (model.before, model.last) = (model.last, self.steps);
        }
        let here = self.entries.get_mut(key).map(|entry| std::mem::replace(&mut entry.last_read, self.steps));
        // A step that is tried again reads the same as the one before.
        if let Some(read) = here.or_else(|| self.left.remove(key)).filter(|&read| read < model.before) {
            model.again = model.again.max(read);
        }
        here.is_some()
    }

    /// What is needed last leaves first, which is the lower number here: weights of models that the last step didn't read,
    /// unread longest first. Then those of its own model that a round has passed over. Then its others, read last first:
    /// a model that goes round its blocks needs the one it just read last. What the last step itself read leaves after
    /// all others, as a chat's next step reads it again. Just before that goes what a draft head's target read last, the
    /// head's own first: a head's step only runs if the target's weights stay ([`Self::unread_since`]).
    fn leaves(&self, key: &WeightKey, last_read: u64) -> (u8, u64) {
        match self.models.get(&key.0) {
            Some(model) if model.last == self.steps => match last_read {
                last if last == self.steps => (4, 0),
                last if self.target_step.is_some_and(|step| last >= step) => (3, u64::MAX - last),
                last if last < model.again => (1, last),
                last => (2, u64::MAX - last),
            },
            _ => (0, last_read),
        }
    }

    /// The weights that a round of the model that just ran has passed over.
    pub(super) fn passed_over(&self) -> BTreeSet<WeightKey> {
        let passed = |(key, entry): &(&WeightKey, &PinnedEntry<V>)| self.leaves(key, entry.last_read).0 == 1;
        self.entries.iter().filter(passed).map(|(key, _)| key.clone()).collect()
    }

    /// Says which step was the last of the model that a draft head writes for, if there is one.
    pub(super) fn set_target_step(&mut self, step: Option<u64>) {
        self.target_step = step;
    }

    /// The last step prepared.
    pub(super) fn step(&self) -> u64 {
        self.steps
    }

    /// Bytes of the weights that can leave, that no step from `step` on has read and `needed` doesn't name.
    pub(super) fn unread_since(&self, step: u64, needed: &BTreeSet<WeightKey>) -> u64 {
        let unread = self.idle_victims(u64::MAX, |key| self.entries[key].last_read >= step || needed.contains(key));
        unread.iter().map(|key| self.entries[key].bytes).sum()
    }

    // A slab remains allocated until the last slice drops. Retire all its keys in one
    // operation, then let prepare restage only the siblings still needed by the new plan.
    // Returning every retired key also invalidates any graph referencing a sibling.
    pub(super) fn retain(&mut self, mut keep: impl FnMut(&WeightKey) -> bool) -> Vec<WeightKey> {
        let mut removed = BTreeSet::new();
        let mut slabs = BTreeSet::new();
        for (key, entry) in &self.entries {
            if !keep(key) {
                removed.insert(key.clone());
                if let Some(owner) = entry.buf.shared_owner() {
                    slabs.insert(owner);
                }
            }
        }
        if !slabs.is_empty() {
            for (key, entry) in &self.entries {
                if entry.buf.shared_owner()
                    .is_some_and(|owner| slabs.contains(&owner))
                {
                    removed.insert(key.clone());
                }
            }
        }
        for key in &removed {
            if let Some(old) = self.entries.remove(key) {
                self.total_bytes = self.total_bytes.saturating_sub(old.bytes);
                self.left.insert(key.clone(), old.last_read);
            }
        }
        self.left.retain(|key, last| self.models.get(&key.0).is_some_and(|model| *last > model.again));
        removed.into_iter().collect()
    }

    /// Pick whole allocations in the order of [`Self::leaves`]. Rank a slab by its last-read sibling; one with a weight that
    /// `stays` stays whole. Collect while all references are still alive, before invalidating the graph cache.
    pub(super) fn idle_victims(&self, target: u64, stays: impl Fn(&WeightKey) -> bool) -> BTreeSet<WeightKey> {
        if target == 0 {
            return BTreeSet::new();
        }
        #[derive(Default)]
        struct Group<'a> {
            keys: Vec<&'a WeightKey>,
            owners: usize,
            stays: bool,
            touched: u64,
            leaves: (u8, u64),
            bytes: u64,
        }
        let mut groups = Vec::<Group<'_>>::new();
        let mut shared = BTreeMap::new();
        for (key, entry) in &self.entries {
            let index = match entry.buf.shared_owner() {
                Some(id) => *shared.entry(id).or_insert(groups.len()),
                None => groups.len(),
            };
            if index == groups.len() {
                groups.push(Group::default());
            }
            let g = &mut groups[index];
            g.keys.push(key);
            g.owners = g.owners.max(entry.buf.owners());
            g.stays |= stays(key);
            if g.keys.len() == 1 || entry.last_read > g.touched {
                (g.touched, g.leaves) = (entry.last_read, self.leaves(key, entry.last_read));
            }
            g.bytes = g.bytes.saturating_add(entry.bytes);
        }
        // A separate borrower still pins this allocation. Removing cache entries
        // would cause a reload without releasing the physical slab.
        groups.retain(|g| !g.stays && g.owners == g.keys.len());
        groups.sort_by_key(|g| (g.leaves, g.bytes));
        let mut need = target;
        let mut removed = BTreeSet::new();
        for cohort in groups.chunk_by(|a, b| a.leaves == b.leaves) {
            let mut left = cohort;
            while need > 0 && !left.is_empty() {
                // Smallest adequate victim, otherwise take the largest remaining.
                let i = left.partition_point(|g| g.bytes < need).min(left.len() - 1);
                let g = &left[i];
                removed.extend(g.keys.iter().copied().cloned());
                need = need.saturating_sub(g.bytes);
                left = &left[..i];
            }
            if need == 0 {
                break;
            }
        }
        removed
    }

    /// [`Self::idle_victims`] for a step whose plan leaves room for the weights that only other steps of its model read: of
    /// its model those leave first that it `reads` itself, as it copies them in.
    pub(super) fn idle_victims_for<W>(
        &self,
        target: u64,
        reads: Option<&BTreeMap<WeightKey, W>>,
        stays: impl Fn(&WeightKey) -> bool,
    ) -> BTreeSet<WeightKey> {
        let Some(reads) = reads else { return self.idle_victims(target, stays) };
        let beside = self.read_beside(reads);
        let mut victims = self.idle_victims(target, |key| stays(key) || beside(key));
        let freed: u64 = victims.iter().map(|key| self.entries[key].bytes).sum();
        let more = self.idle_victims(target.saturating_sub(freed), |key| stays(key) || victims.contains(key));
        victims.extend(more);
        victims
    }

    pub(super) fn clear(&mut self) {
        self.entries.clear();
        self.total_bytes = 0;
        self.models.clear();
        self.left.clear();
    }

    pub(super) fn evict_where(&mut self, evicts: impl Fn(&WeightKey) -> bool) -> (Vec<WeightKey>, u64) {
        let before = self.total_bytes;
        let removed = self.retain(|key| !evicts(key));
        (removed, before - self.total_bytes)
    }

    /// Evict just enough pinned slabs to free at least `target_bytes`, prioritizing auxiliary
    /// non-`"model"` slots (e.g. VAE / audio VAE) before touching resident DiT `"model"` blocks.
    pub(super) fn evict_to_free_bytes(&mut self, target_bytes: u64) -> (Vec<WeightKey>, u64) {
        if target_bytes == 0 || self.entries.is_empty() {
            return (Vec::new(), 0);
        }
        let before = self.total_bytes;
        let mut all_removed = Vec::new();
        // Pass 1: evict auxiliary non-"model" slots first (preserves hot DiT blocks on 24 GiB GPUs).
        if self.entries.keys().any(|k| k.0 != "model") {
            all_removed.extend(self.retain(|k| k.0 == "model"));
        }
        // Pass 2: if still short of `target_bytes`, evict tail slabs one slab at a time.
        while before.saturating_sub(self.total_bytes) < target_bytes {
            let Some(victim) = self.entries.keys().next_back().cloned() else {
                break;
            };
            all_removed.extend(self.retain(|k| k != &victim));
        }
        (all_removed, before.saturating_sub(self.total_bytes))
    }
}

/// Where a run's in-place inputs are, and how many bytes they have there.
#[cfg(any(feature = "cuda", test))]
pub(super) type Places = BTreeMap<ValId, (u64, u64)>;

#[cfg(any(feature = "cuda", test))]
pub(super) struct CapturedComputeGraph {
    pub(super) fingerprint: GraphFingerprint,
    pub(super) plan_layout_digest: [u8; 32],
    pub(super) arena_va: u64,
    pub(super) pinned_vas: BTreeMap<WeightKey, u64>,
    pub(super) places: Places,
    /// What lets it follow them, if the driver can.
    #[cfg(feature = "cuda")]
    pub(super) sites: Option<super::follow::Sites>,
    pub(super) lease: GraphSlotLease,
    pub(super) last_touch: u64,
}

/// Captured CUDA Graphs, one per fingerprint. The longest unused leave when there are too many.
#[cfg(any(feature = "cuda", test))]
pub(super) struct CapturedGraphCache {
    entries: BTreeMap<GraphFingerprint, CapturedComputeGraph>,
    max_entries: usize,
    touch_seq: u64,
}

#[cfg(any(feature = "cuda", test))]
impl CapturedGraphCache {
    pub(super) fn new(max_entries: usize) -> Self {
        Self { entries: BTreeMap::new(), max_entries, touch_seq: 0 }
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(feature = "cuda")]
    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub(super) fn is_fingerprint_live(
        &self,
        fingerprint: GraphFingerprint,
        lease_live: impl Fn(GraphSlotLease) -> bool,
    ) -> bool {
        self.entries
            .get(&fingerprint)
            .is_some_and(|e| lease_live(e.lease))
    }

    /// The slot of the graph captured for this. Its [`Places`] may be others.
    pub(super) fn replayable_slot(
        &mut self,
        fingerprint: GraphFingerprint,
        plan_layout_digest: [u8; 32],
        arena_va: u64,
        pinned_vas: &BTreeMap<WeightKey, u64>,
        lease_live: impl Fn(GraphSlotLease) -> bool,
    ) -> Option<usize> {
        let entry = self.entries.get_mut(&fingerprint)?;
        if entry.plan_layout_digest == plan_layout_digest
            && entry.arena_va == arena_va
            && entry.pinned_vas == *pinned_vas
            && lease_live(entry.lease)
        {
            self.touch_seq = self.touch_seq.saturating_add(1);
            entry.last_touch = self.touch_seq;
            Some(entry.lease.slot_idx)
        } else {
            None
        }
    }

    /// Where the in-place inputs of the graph captured for this are now.
    #[cfg(feature = "cuda")]
    pub(super) fn places(&self, fingerprint: GraphFingerprint) -> Option<&Places> {
        self.entries.get(&fingerprint).map(|entry| &entry.places)
    }

    #[cfg(feature = "cuda")]
    pub(super) fn sites(&self, fingerprint: GraphFingerprint) -> Option<&super::follow::Sites> {
        self.entries.get(&fingerprint)?.sites.as_ref()
    }

    pub(super) fn take_entry(
        &mut self,
        fingerprint: GraphFingerprint,
    ) -> Option<CapturedComputeGraph> {
        self.entries.remove(&fingerprint)
    }

    pub(super) fn insert(&mut self, mut entry: CapturedComputeGraph) -> Vec<GraphSlotLease> {
        let mut evicted = Vec::new();
        if self.max_entries == 0 {
            evicted.push(entry.lease);
            return evicted;
        }
        if let Some(old) = self.entries.remove(&entry.fingerprint)
            && old.lease != entry.lease
        {
            evicted.push(old.lease);
        }
        while self.entries.len() >= self.max_entries {
            let lru_fp = self
                .entries
                .iter()
                .min_by(|(fa, a), (fb, b)| a.last_touch.cmp(&b.last_touch).then_with(|| fa.cmp(fb)))
                .map(|(fp, _)| *fp);
            let Some(fp) = lru_fp else { break };
            if let Some(old) = self.entries.remove(&fp) {
                evicted.push(old.lease);
            }
        }
        self.touch_seq = self.touch_seq.saturating_add(1);
        entry.last_touch = self.touch_seq;
        self.entries.insert(entry.fingerprint, entry);
        evicted
    }

    pub(super) fn retire_referencing_keys(
        &mut self,
        evicted_keys: &BTreeSet<WeightKey>,
    ) -> Vec<GraphSlotLease> {
        if evicted_keys.is_empty() {
            return Vec::new();
        }
        let stale: Vec<GraphFingerprint> = self
            .entries
            .iter()
            .filter(|(_, e)| e.pinned_vas.keys().any(|k| evicted_keys.contains(k)))
            .map(|(fp, _)| *fp)
            .collect();
        stale
            .into_iter()
            .filter_map(|fp| self.entries.remove(&fp).map(|e| e.lease))
            .collect()
    }

    pub(super) fn retire_all(&mut self) -> Vec<GraphSlotLease> {
        std::mem::take(&mut self.entries)
            .into_values()
            .map(|e| e.lease)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SmArch;
    use crate::author::{MemoryWeightResolver, Net};
    use crate::exec::cuda_backend::{Lies, LiveExecBackend};
    use crate::exec::executor::{ExecBackend, ExecError, OomStepDownRunner, Stays, execute_plan};
    use crate::exec::graph::{DType, GraphBuilder, OpGraph, PrecisionReq, TensorDesc, ValId, WeightEncoding, WeightRef};
    use crate::exec::kernels::ExecTarget;
    use crate::exec::planner::{CompiledPlan, HardwareBudget, PlanLadder, compile_plan_ladder};
    use crate::exec::tensor_store::{ExecInput, ExecOutputBinding};
    use crate::engine::{Engine, GraphSlotTable};
    use std::sync::Arc;

    fn wkey(name: &str) -> WeightKey {
        ("model".to_owned(), name.to_owned())
    }

    #[test]
    fn cr454_no_partial_credit_for_a_slab_with_a_live_sibling() {
        let mut cache = PinnedWeightCache::new();
        // Two ordinary slices and a last slice that owns the 128-byte padding.
        let slab = Arc::new(vec![0_u8; 896]);
        let live = Arc::downgrade(&slab);
        cache.insert(wkey("q"), Arc::clone(&slab), 256);
        cache.insert(wkey("k"), Arc::clone(&slab), 256);
        cache.insert(wkey("v"), slab, 384);
        cache.insert(wkey("other"), Arc::new(vec![0_u8; 256]), 256);
        let required = BTreeSet::from([wkey("q"), wkey("other")]);
        let (mut removed, credit) = cache.evict_where(|k| !required.contains(k));
        let released = if live.upgrade().is_none() { 896 } else { 0 };
        assert_eq!(credit, released, "credited bytes still held by the Q view");
        assert_eq!(cache.total_bytes(), 1152 - released);
        removed.sort();
        assert_eq!(removed, [wkey("k"), wkey("q"), wkey("v")]);
        assert_eq!(cache.total_bytes(), 256);
        assert!(cache.contains_key(&wkey("other")));
        // A subsequent prepare can reload Q alone into the smaller grant.
        cache.insert(wkey("q"), Arc::new(vec![0_u8; 256]), 256);
        assert_eq!(cache.total_bytes(), 512);
    }

    #[test]
    fn idle_trim_respects_hot_siblings_and_external_borrowers() {
        let mut cache = PinnedWeightCache::new();
        let slab = Arc::new(());
        cache.insert(wkey("k"), Arc::clone(&slab), 2);
        cache.insert(wkey("q"), Arc::clone(&slab), 3);
        cache.insert(wkey("v"), Arc::new(()), 4);
        cache.insert(wkey("cold"), Arc::new(()), 2);
        cache.begin_step();
        assert!(cache.read(&wkey("q")) && !cache.read(&wkey("never loaded")));
        let none = |_: &WeightKey| false;
        assert!(cache.idle_victims(0, none).is_empty());
        assert_eq!(cache.idle_victims(2, none), BTreeSet::from([wkey("cold")]));
        assert_eq!(cache.idle_victims(4, none), BTreeSet::from([wkey("v")]));
        assert_eq!(cache.idle_victims(u64::MAX, none),
            BTreeSet::from([wkey("cold"), wkey("v")]));
        drop(slab);
        assert_eq!(cache.idle_victims(5, none),
            BTreeSet::from([wkey("cold"), wkey("v")]));
        let victims = cache.idle_victims(7, none);
        assert!(victims.contains(&wkey("q")) && victims.contains(&wkey("k")));
        // One that is still read keeps its whole slab.
        assert_eq!(cache.idle_victims(u64::MAX, |key| key.1 == "k"), BTreeSet::from([wkey("cold"), wkey("v")]));
        cache.insert(("another model".to_owned(), "k".to_owned()), Arc::new(()), 64);
        assert_eq!(cache.bytes_beside(&BTreeMap::from([(wkey("k"), ())])), 3 + 4 + 2);
    }

    /// A question without a picture left room for the encoder of the picture before it, and copied a block more for that.
    #[test]
    fn a_prompt_leaves_room_for_what_its_answer_reads_and_not_for_an_encoder() {
        let mut cache = PinnedWeightCache::new();
        for (name, bytes) in [("blocks", 8), ("output", 4), ("encoder", 2)] {
            cache.insert(wkey(name), Arc::new(()), bytes);
        }
        let prompt = BTreeMap::from([(wkey("blocks"), ())]);
        assert_eq!(cache.bytes_read_beside(&prompt), 4 + 2, "nobody has read any of them");
        for step in [&["encoder"][..], &["blocks"], &["blocks", "output"], &["blocks", "output"]] {
            cache.begin_step();
            step.iter().for_each(|name| assert!(cache.read(&wkey(name))));
        }
        assert_eq!(cache.bytes_read_beside(&prompt), 4);
        assert_eq!(cache.idle_victims_for(1, Some(&prompt), |key| key.1 == "blocks"), BTreeSet::from([wkey("encoder")]));
    }

    /// Steps on a card with room for `room` weights of one byte.
    struct Card {
        cache: PinnedWeightCache<Vec<u8>>,
        room: u64,
    }

    impl Card {
        fn new(room: u64) -> Self {
            Self { cache: PinnedWeightCache::new(), room }
        }

        /// Runs a step that reads `model`'s weights and says how many it loads.
        fn step(&mut self, model: &str, weights: impl IntoIterator<Item = usize>) -> u64 {
            let reads: BTreeSet<WeightKey> = weights.into_iter().map(|w| (model.to_owned(), w.to_string())).collect();
            self.cache.begin_step();
            let missing: Vec<&WeightKey> = reads.iter().filter(|key| !self.cache.read(key)).collect();
            let lacking = (self.cache.total_bytes() + missing.len() as u64).saturating_sub(self.room);
            let victims = self.cache.idle_victims(lacking, |key| reads.contains(key));
            self.cache.evict_where(|key| victims.contains(key));
            for key in &missing {
                self.cache.insert((*key).clone(), vec![0], 1);
            }
            assert!(self.cache.total_bytes() <= self.room);
            missing.len() as u64
        }

        /// One round of a model that computes each of its `blocks` by itself.
        fn round(&mut self, model: &str, blocks: usize) -> u64 {
            (0..blocks).map(|block| self.step(model, [block])).sum()
        }
    }

    #[test]
    fn a_model_that_goes_round_its_blocks_loads_only_those_without_room() {
        for (blocks, room) in [(32, 24), (50, 21), (32, 31)] {
            let mut card = Card::new(room);
            // A text encoder and a refiner, read once.
            card.step("text", [0]);
            card.step("model", [1000]);
            let without_room = blocks as u64 - room;
            let rounds = [blocks as u64, without_room + 1, without_room, without_room];
            assert_eq!([(); 4].map(|()| card.round("model", blocks)), rounds);

            // As many if each block is computed twice, or tried again for lack of room.
            let mut card = Card::new(room);
            card.step("model", [1000]);
            let twice = |card: &mut Card| (0..blocks).map(|b| card.step("model", [b]) + card.step("model", [b])).sum::<u64>();
            assert_eq!([(); 4].map(|()| twice(&mut card)), rounds);
        }
    }

    /// By size alone the output matrix left for a prompt's larger step, and with it blocks that the last step loaded again.
    #[test]
    fn what_only_other_steps_read_leaves_after_what_the_step_copies_in() {
        let mut cache = PinnedWeightCache::new();
        let key = |slot: &str, name: &str| (slot.to_owned(), name.to_owned());
        let weights = [("picture", "c", 1), ("chat", "a", 2), ("chat", "b", 2), ("chat", "matrix", 5), ("chat", "stays", 9)];
        for (slot, name, bytes) in weights {
            cache.insert(key(slot, name), Arc::new(()), bytes);
        }
        for step in [&weights[..1], &weights[1..], &weights[4..]] {
            cache.begin_step();
            assert!(step.iter().all(|&(slot, name, _)| cache.read(&key(slot, name))));
        }
        let reads = ["a", "b", "stays"].map(|name| (key("chat", name), ())).into();
        let leave = |target, reads: Option<&BTreeMap<_, ()>>| -> Vec<String> {
            let victims = cache.idle_victims_for(target, reads, |key| key.1 == "stays");
            victims.into_iter().map(|(_, name)| name).collect()
        };
        assert_eq!(leave(5, None), ["matrix", "c"]);
        assert_eq!(leave(5, Some(&reads)), ["a", "b", "c"]);
        assert_eq!(leave(6, Some(&reads)), ["a", "b", "matrix", "c"]);
    }

    #[test]
    fn other_models_weights_leave_first_then_those_passed_over_then_the_block_just_read() {
        let mut card = Card::new(8);
        card.step("text", [0]);
        card.step("model", [9]);
        card.round("model", 4);
        card.step("model", [0]);
        card.step("model", [1]);
        let mut gone = BTreeSet::new();
        let order: Vec<_> = (1..=6)
            .map(|n| {
                let before = std::mem::replace(&mut gone, card.cache.idle_victims(n, |_| false));
                gone.difference(&before).cloned().collect::<Vec<_>>()
            })
            .collect();
        // A round has passed 9 by. Of the blocks, 0 was read before 1, and 2 comes next. The last step's own leaves last.
        let expected = [("text", 0), ("model", 9), ("model", 0), ("model", 3), ("model", 2), ("model", 1)];
        assert_eq!(order, expected.map(|(model, weight)| vec![(model.to_owned(), weight.to_string())]));
    }

    /// The numbers behind each are what it loaded when the weights unread for longest left first.
    #[test]
    fn models_that_take_turns_load_no_more_than_when_the_unread_left_first() {
        let turns = |room, turn: &dyn Fn(&mut Card) -> u64| {
            let mut card = Card::new(room);
            let _first = turn(&mut card);
            [(); 4].map(|()| turn(&mut card))
        };
        let whole = turns(5, &|card| card.step("chat", 0..4) + card.step("picture", 0..3));
        assert_eq!(whole, [4; 4]); // 4
        let chat_and_blocks = turns(5, &|card| card.step("chat", 0..2) + card.round("picture", 4));
        assert_eq!(chat_and_blocks, [2; 4]); // 5
        let two_in_blocks = turns(6, &|card| card.round("a", 4) + card.round("b", 4));
        assert_eq!(two_in_blocks, [4; 4]); // 8
        // A prompt and three steps of the answer, which share all but one weight.
        let answers = turns(6, &|card| card.step("chat", 0..6) + (0..3).map(|_| card.step("chat", (0..5).chain([6]))).sum::<u64>());
        assert_eq!(answers, [2; 4]); // 2
    }

    /// A picture encoder, a model and its draft head share a slot, and one of nine weights has no room. The encoder makes
    /// way for the head's step, and the head for the encoder's, but the model that both work for for neither.
    #[test]
    fn a_draft_heads_target_stays_while_encoder_and_head_make_way_for_each_other() {
        let mut card = Card::new(8);
        let (encoder, target, head) = (0..2, 2..8, 8..9);
        let mut target_step = None;
        let mut step = |weights: &std::ops::Range<usize>, of_head: bool| {
            card.cache.set_target_step(target_step);
            let loaded = card.step("chat", weights.clone());
            target_step = if of_head { target_step } else { Some(card.cache.step()) };
            loaded
        };
        let message = |step: &mut dyn FnMut(&std::ops::Range<usize>, bool) -> u64| {
            [step(&encoder, false), step(&target, false), step(&head, true), step(&target, false), step(&head, true), step(&target, false)]
        };
        assert_eq!(message(&mut step), [2, 6, 1, 0, 0, 0]);
        assert_eq!([message(&mut step), message(&mut step)], [[1, 0, 1, 0, 0, 0]; 2]);
    }

    fn budget() -> HardwareBudget {
        HardwareBudget {
            usable_vram_bytes: 64 << 20,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        }
    }

    /// Three layers with a weight of `width` squared each, `slot`'s `name`.0 to `name`.2, their plans and an input.
    fn three_layers(slot: &str, name: &str, width: usize) -> (OpGraph, PlanLadder, BTreeMap<ValId, Vec<u8>>) {
        let mut gb = GraphBuilder::new();
        let mut x = gb.input("x", TensorDesc::contiguous([4, width], DType::F32));
        for b in 0..3 {
            let block = gb.block_enter(format!("block {b}"));
            let w = WeightRef::new(slot, format!("{name}.{b}"), 4 * (width * width) as u64, WeightEncoding::F32);
            x = gb.linear(format!("linear {b}"), x, width, width, w, None, PrecisionReq::exact_dense());
            gb.block_exit(block);
        }
        gb.mark_output(x);
        let g = gb.finish().unwrap();
        let ladder = compile_plan_ladder(&g, ExecTarget::CpuRef, &budget()).unwrap();
        let inputs = BTreeMap::from([(g.inputs[0], vec![0u8; 16 * width])]);
        (g, ladder, inputs)
    }

    #[test]
    fn a_step_that_lacks_memory_gives_back_unread_weights_and_keeps_its_own() {
        let mut be = LiveExecBackend::new(Engine::cpu_with_vram_budget(SmArch::Sm120, 64 << 20));
        be.set_retain_pinned_within_budget(true);
        for (name, b) in ["a", "b"].into_iter().flat_map(|name| (0..3).map(move |b| (name, b))) {
            be.insert_weight_f32("model", format!("{name}.{b}"), &vec![1.0; 256]);
            be.insert_weight_f32("other", format!("{name}.{b}"), &vec![1.0; 256]);
        }
        let (ga, la, ia) = three_layers("model", "a", 16);
        let (gb, lb, ib) = three_layers("model", "b", 16);
        OomStepDownRunner::run(&ga, &la, &mut be, &ia).unwrap();
        // An error names one allocation. Room is made for all weights that the plan still has to load.
        let (whole, none) = (lb.primary().unwrap(), BTreeSet::new());
        let peak = whole.peak_total_vram_bytes;
        assert_eq!(be.release_idle(&gb, whole, peak, (1, 0), &none, Stays::Running), 3 * 1024);
        OomStepDownRunner::run(&ga, &la, &mut be, &ia).unwrap();
        OomStepDownRunner::run(&gb, &lb, &mut be, &ib).unwrap();
        assert_eq!(be.resident_pinned_weight_count(), 6);
        let loaded = be.stats().pinned_bytes_uploaded_total;
        // Against a limit that the tensors in use pass by themselves no weight helps.
        let used = be.import_tensor(TensorDesc::contiguous([1, 16], DType::F32), &[1; 64]).unwrap();
        be.config.oom_limit_bytes = Some(peak);
        assert_eq!(be.release_idle(&gb, whole, peak, (1, 0), &BTreeSet::from([used.id()]), Stays::Running), 0);
        be.config.oom_limit_bytes = None;
        be.release_tensor(&used).unwrap();

        // The other model's weights make room, and nothing is read again.
        be.inject_oom_once_at_node = Some(gb.blocks[2].enter_node);
        let (_, receipt) = OomStepDownRunner::run(&gb, &lb, &mut be, &ib).unwrap();
        assert_eq!(receipt.step_downs, 0);
        assert!(be.resident_pinned_weight_count() < 6);
        assert_eq!(be.stats().pinned_bytes_uploaded_total, loaded);

        // With nothing unread left, the next tier goes on with the weights it shares.
        be.set_retain_pinned_within_budget(false);
        OomStepDownRunner::run(&gb, &lb, &mut be, &ib).unwrap();
        assert_eq!(be.resident_pinned_weight_count(), 3);
        be.inject_oom_once_at_node = Some(gb.blocks[2].enter_node);
        let (_, receipt) = OomStepDownRunner::run(&gb, &lb, &mut be, &ib).unwrap();
        assert_eq!(receipt.step_downs, 1);
        let smaller = lb.plan(receipt.winning_tier_index).unwrap();
        assert_eq!(be.resident_pinned_weight_count(), smaller.resident_weights(&gb).count());
        assert_eq!(be.stats().pinned_bytes_uploaded_total, loaded);

        // If the caller can give up something before weights, only those of other models leave, and no lower tier runs.
        be.set_retain_pinned_within_budget(true);
        let (go, lo, io) = three_layers("other", "a", 16);
        for (g, l, i) in [(&ga, &la, &ia), (&go, &lo, &io), (&gb, &lb, &ib)] {
            OomStepDownRunner::run(g, l, &mut be, i).unwrap();
        }
        assert_eq!(be.resident_pinned_weight_count(), 9);
        let runner = OomStepDownRunner::new().with_first_plan_only(true);
        let kept = be.import_tensor(TensorDesc::contiguous([1, 16], DType::F32), &[1; 64]).unwrap();
        be.running = BTreeSet::from([kept.id()]);
        while be.resident_pinned_weight_count() > 6 {
            let before = be.resident_pinned_weight_count();
            be.inject_oom_once_at_node = Some(gb.blocks[2].enter_node);
            runner.run_host(&gb, &lb, &mut be, &ib).unwrap();
            assert!(be.resident_pinned_weight_count() < before);
        }
        be.inject_oom_once_at_node = Some(gb.blocks[2].enter_node);
        let failed = runner.run_host(&gb, &lb, &mut be, &ib);
        assert!(matches!(failed, Err(ExecError::LadderExhausted { attempted: 1, .. })));
        assert_eq!(be.resident_pinned_weight_count(), 6);
        assert!(!be.tensor_store.is_in_host_ram_tier(&kept).unwrap(), "what the request keeps stays too");
        // Nor does it leave before the step, while the caller can give up something else.
        be.config.oom_limit_bytes = Some(peak + 32);
        be.enforce_persistent_host_ram_tier(peak, 0, &none).unwrap();
        assert!(!be.tensor_store.is_in_host_ram_tier(&kept).unwrap());
        be.running.clear();
        be.enforce_persistent_host_ram_tier(peak, 0, &none).unwrap();
        assert!(be.tensor_store.is_in_host_ram_tier(&kept).unwrap());
        // It makes way for what is in use beside all that is counted, too.
        be.config.oom_limit_bytes = Some(peak + 64);
        assert!(be.bring_back(&kept, 64).unwrap());
        for (uncounted, leaves) in [(0, false), (1, true)] {
            be.uncounted = uncounted;
            be.enforce_persistent_host_ram_tier(peak, 0, &none).unwrap();
            assert_eq!(be.tensor_store.is_in_host_ram_tier(&kept).unwrap(), leaves, "{uncounted} B uncounted");
        }
    }

    /// A new chat's state took the working memory that its next step had to make anew, while weights lay there that no step
    /// had read for a round.
    #[test]
    fn weights_passed_over_make_room_for_state_before_working_memory() {
        let mut be = LiveExecBackend::new(Engine::cpu_with_vram_budget(SmArch::Sm120, 64 << 20));
        be.set_retain_pinned_within_budget(true);
        for (name, b) in ["a", "b", "c"].into_iter().flat_map(|name| (0..3).map(move |b| (name, b))) {
            be.insert_weight_f32("model", format!("{name}.{b}"), &vec![1.0; 256]);
        }
        for name in ["c", "a", "b", "a", "b"] {
            let (graph, ladder, inputs) = three_layers("model", name, 16);
            OomStepDownRunner::run(&graph, &ladder, &mut be, &inputs).unwrap();
        }
        let working = be.allocated_arena_bytes();
        assert!(working > 0 && be.resident_pinned_weight_count() == 9);
        be.config.oom_limit_bytes = Some(be.resident_pinned_bytes() + working as u64);
        assert!(be.make_room_for_state(64));
        assert_eq!((be.resident_pinned_weight_count(), be.allocated_arena_bytes()), (8, working));
    }

    /// Loading left no room for what the step makes, and it was tried again once something idle had left for that.
    #[test]
    fn weights_make_room_for_a_steps_outputs_before_it_is_tried() {
        let mut be = LiveExecBackend::new(Engine::cpu_with_vram_budget(SmArch::Sm120, 64 << 20));
        be.set_retain_pinned_within_budget(true);
        for (name, b) in ["a", "b"].into_iter().flat_map(|name| (0..3).map(move |b| (name, b))) {
            be.insert_weight_f32("model", format!("{name}.{b}"), &vec![1.0; 256]);
        }
        let (graph, ladder, inputs) = three_layers("model", "a", 16);
        OomStepDownRunner::run(&graph, &ladder, &mut be, &inputs).unwrap();
        let (graph, ladder, inputs) = three_layers("model", "b", 16);
        let inputs = inputs.iter().map(|(&id, bytes)| (id, ExecInput::Host(bytes))).collect();
        let on_card = BTreeMap::from([(graph.outputs[0], ExecOutputBinding::Device)]);
        let plan = ladder.primary().unwrap();
        // Room for six weights and the arena, and for all but a byte of the output.
        let limit = plan.held_bytes + 256;
        be.config.oom_limit_bytes = Some(limit);
        be.uncounted = limit - (6 * 1024 + plan.arena.total_arena_bytes + 255);
        be.execute_plan_with_bindings(&graph, plan, &inputs, &on_card).unwrap();
        assert_eq!(be.resident_pinned_weight_count(), 5);
    }

    /// Fails if weights are loaded, or leave, for a step whose outputs don't fit beside its smallest plan.
    #[test]
    fn a_step_whose_outputs_never_fit_moves_no_weight() {
        let mut be = LiveExecBackend::new(Engine::cpu_with_vram_budget(SmArch::Sm120, 64 << 20));
        for (name, b) in ["a", "b"].into_iter().flat_map(|name| (0..3).map(move |b| (name, b))) {
            be.insert_weight_f32("model", format!("{name}.{b}"), &vec![1.0; 256]);
        }
        let (graph, ladder, inputs) = three_layers("model", "a", 16);
        OomStepDownRunner::run(&graph, &ladder, &mut be, &inputs).unwrap();
        let loaded = be.stats().pinned_bytes_uploaded_total;

        let (graph, ladder, inputs) = three_layers("model", "b", 16);
        let inputs = inputs.iter().map(|(&id, bytes)| (id, ExecInput::Host(bytes))).collect();
        let on_card = BTreeMap::from([(graph.outputs[0], ExecOutputBinding::Device)]);
        let least = ladder.peak(ladder.last()) + CompiledPlan::surviving_output_bytes(ExecTarget::CpuRef, &graph, [graph.outputs[0]]);
        let run = |be: &mut LiveExecBackend| OomStepDownRunner::new().run_bound(&graph, &ladder, be, &inputs, &on_card);
        be.config.oom_limit_bytes = Some(least - 1);
        assert!(matches!(run(&mut be), Err(ExecError::OutOfMemory { .. })));
        assert_eq!((be.resident_pinned_weight_count(), be.stats().pinned_bytes_uploaded_total), (3, loaded));
        be.config.oom_limit_bytes = Some(least);
        run(&mut be).unwrap();
    }

    /// Once a request that ended near the limit threw away what it had worked with, and the next one made it again. Fails if that
    /// comes back, or if whoever lacks room gets weights before it.
    #[test]
    fn what_a_request_worked_with_stays_until_somebody_lacks_room() {
        let mut be = LiveExecBackend::new(Engine::cpu_with_vram_budget(SmArch::Sm120, 64 << 20));
        be.set_retain_pinned_within_budget(true);
        for b in 0..3 {
            be.insert_weight_f32("model", format!("a.{b}"), &vec![1.0; 256]);
        }
        let (g, ladder, inputs) = three_layers("model", "a", 16);
        be.config.oom_limit_bytes = Some(ladder.primary().unwrap().peak_total_vram_bytes);
        let request = |be: &mut LiveExecBackend| {
            OomStepDownRunner::run(&g, &ladder, be, &inputs).unwrap();
            be.settle_request_keep_warm(true);
            (be.stats().total_device_allocations, be.stats().pinned_bytes_uploaded_total)
        };
        let first = request(&mut be);
        assert_eq!(request(&mut be), first, "the second one has it all");
        let worked_with = be.idle_scratch_bytes();
        assert!(worked_with > 0);
        be.reclaim_idle_storage(worked_with);
        assert_eq!((be.idle_scratch_bytes(), be.resident_pinned_weight_count()), (0, 3));

        // The next one of an image model starts with another stage.
        OomStepDownRunner::run(&g, &ladder, &mut be, &inputs).unwrap();
        be.settle_request_keep_warm(false);
        assert_eq!((be.idle_scratch_bytes(), be.resident_pinned_weight_count()), (0, 3));
    }

    /// The GPU in a step, and RAM where a tensor should have gone there before it.
    #[test]
    fn a_run_ends_with_what_its_last_plan_lacked() {
        use crate::{Memory, ShortAt, Shortage};
        let mut be = LiveExecBackend::new(Engine::cpu_with_vram_budget(SmArch::Sm120, 64 << 20));
        for b in 0..3 {
            be.insert_weight_f32("model", format!("a.{b}"), &vec![1.0; 256]);
        }
        let (graph, ladder, inputs) = three_layers("model", "a", 16);
        let runner = OomStepDownRunner::new().with_first_plan_only(true);
        let lacked = |be: &mut LiveExecBackend| match runner.run_host(&graph, &ladder, be, &inputs) {
            Err(ExecError::LadderExhausted { attempted: 1, short, .. }) => short,
            other => panic!("{other:?}"),
        };
        let limit = ladder.peak(0) + 32;
        be.config.oom_limit_bytes = Some(limit);
        be.inject_oom_once_at_node = Some(graph.blocks[2].enter_node);
        let short = lacked(&mut be);
        let weights = Some(3 * 1024);
        assert_eq!((short.memory, short.at, short.limit, short.weights), (Memory::Gpu, ShortAt::Step, Some(limit), weights));

        let row = TensorDesc::contiguous([1, 16], DType::F32);
        let _state = be.import_tensor(row.clone(), &[1; 64]).unwrap();
        be.set_host_ram_tier_budget(varena::PinnedHostBudget::with_limit(8));
        let ram = Shortage { asked: Some(64), free: Some(8), reserved: Some(0), limit: Some(8), weights, ..Shortage::of(Memory::Ram, ShortAt::HostRamTier) };
        assert_eq!(lacked(&mut be), ram);
        // A new tensor goes there too if the GPU has no room for it.
        be.config.oom_limit_bytes = Some(32);
        let refused = be.import_tensor(row, &[1; 64]).unwrap_err().out_of_memory().unwrap().short;
        assert_eq!(refused, Shortage { at: ShortAt::GpuFull, ..ram });
    }

    #[test]
    fn weights_leave_before_live_state_does_and_a_running_chats_leaves_last() {
        let mut be = LiveExecBackend::new(Engine::cpu_with_vram_budget(SmArch::Sm120, 64 << 20));
        be.set_retain_pinned_within_budget(true);
        let steps = [("other", "a"), ("model", "a"), ("model", "b")].map(|(slot, name)| {
            for b in 0..3 {
                be.insert_weight_f32(slot, format!("{name}.{b}"), &vec![1.0; 256]);
            }
            three_layers(slot, name, 16)
        });
        for (graph, ladder, inputs) in &steps {
            OomStepDownRunner::run(graph, ladder, &mut be, inputs).unwrap();
        }
        // All working memory leaves before a weight does.
        let without_scratch = be.making_room(1024, &BTreeSet::new(), |be| match be.idle_scratch_bytes() {
            0 => Ok(be.resident_pinned_weight_count()),
            held => Err(crate::Error::OutOfMemory(crate::OutOfMemory::gpu(format!("{held} B of scratch")))),
        });
        assert_eq!(without_scratch.unwrap(), 9);
        // A card that has room once only so many weights are on it.
        let state_beside = |be: &mut LiveExecBackend, weights: usize, in_use: &BTreeSet<u64>| {
            be.making_room(1024, in_use, |be| match be.resident_pinned_weight_count() {
                held if held > weights => Err(crate::Error::OutOfMemory(crate::OutOfMemory::gpu(format!("{held} weights")))),
                held => Ok(held),
            })
        };
        let chat = be.import_tensor(TensorDesc::contiguous([1, 16], DType::F32), &[1; 64]).unwrap();
        // The keys of a picture's references went to RAM between two steps, and each later step copied them.
        be.in_place = BTreeMap::from([(steps[2].0.inputs[0], (chat.clone(), Lies::Beside))]);
        assert_eq!(state_beside(&mut be, 6, &BTreeSet::new()).unwrap(), 6);
        assert!(!be.tensor_store.is_in_host_ram_tier(&chat).unwrap());
        be.nothing_runs();
        be.running = BTreeSet::from([chat.id()]);
        assert_eq!(state_beside(&mut be, 4, &BTreeSet::new()).unwrap(), 4);
        assert!(!be.tensor_store.is_in_host_ram_tier(&chat).unwrap());
        // Of the weights, the last step's own are the last to go.
        let loaded = be.stats().pinned_bytes_uploaded_total;
        let (graph, ladder, inputs) = &steps[2];
        OomStepDownRunner::run(graph, ladder, &mut be, inputs).unwrap();
        assert_eq!(be.stats().pinned_bytes_uploaded_total, loaded);
        // None goes for state that the limit has no room for beside the tensors that stay.
        be.config.oom_limit_bytes = Some(1024 + 63);
        assert!(state_beside(&mut be, 0, &BTreeSet::from([chat.id()])).is_err());
        assert_eq!(be.resident_pinned_weight_count(), 4);
        be.config.oom_limit_bytes = None;
        let without_chat = be.making_room(1024, &BTreeSet::new(), |be| match be.tensor_store.is_in_host_ram_tier(&chat) {
            Ok(true) => Ok(be.resident_pinned_weight_count()),
            _ => Err(crate::Error::OutOfMemory(crate::OutOfMemory::gpu("the chat is still there"))),
        });
        assert_eq!(without_chat.unwrap(), 0);
        be.release_tensor(&chat).unwrap();
    }

    /// Fails if a saved chat that nobody reads keeps a draft head off the card, or if what the request keeps leaves for one.
    #[test]
    fn a_saved_chat_makes_way_for_a_step_that_may_push_no_weights_out() {
        let mut be = LiveExecBackend::new(Engine::cpu_with_vram_budget(SmArch::Sm120, 64 << 20));
        be.set_retain_pinned_within_budget(true);
        let [saved, kept] = [1, 2].map(|fill| {
            be.import_tensor(TensorDesc::contiguous([1, 16], DType::F32), &[fill; 64]).unwrap()
        });
        be.config.oom_limit_bytes = Some(100);
        let fits = |be: &mut LiveExecBackend, bytes| {
            be.idle_tensors_make_way(bytes);
            be.weights_stay_beside(bytes, 0, &BTreeSet::new())
        };
        assert!(!fits(&mut be, 36), "nothing says what is kept");
        be.running = BTreeSet::from([kept.id()]);
        assert!(fits(&mut be, 36));
        assert!(!fits(&mut be, 37));
        assert!(be.tensor_store.is_in_host_ram_tier(&saved).unwrap());
        assert!(!be.tensor_store.is_in_host_ram_tier(&kept).unwrap());
    }

    #[test]
    fn only_the_weights_needed_last_leave_and_only_as_many_as_lack_room() {
        // As large as two pages, so that the planner rounds nothing up.
        const WEIGHT: u64 = 4 << 20;
        let mut be = LiveExecBackend::new(Engine::cpu_with_vram_budget(SmArch::Sm120, 64 << 20));
        be.set_retain_pinned_within_budget(true);
        let steps = ["a", "b", "c"].map(|name| {
            for b in 0..3 {
                be.insert_weight_f32("model", format!("{name}.{b}"), &vec![0.001; 1 << 20]);
            }
            let (graph, ladder, inputs) = three_layers("model", name, 1 << 10);
            (graph, ladder.primary().unwrap().clone(), inputs)
        });
        let state = be.import_tensor(TensorDesc::contiguous([1, 1 << 20], DType::F32), &vec![0; WEIGHT as usize]).unwrap();
        // Beside the arena and what a chat keeps there is room for eight of the nine weights.
        be.config.oom_limit_bytes = Some(steps[0].1.arena.total_arena_bytes + 9 * WEIGHT);
        let run = |be: &mut LiveExecBackend, i: usize| {
            let (graph, plan, inputs) = &steps[i];
            execute_plan(graph, plan, be, inputs).unwrap();
            be.stats().pinned_bytes_uploaded_last_run
        };
        assert_eq!([0, 1, 2].map(|i| run(&mut be, i)), [3 * WEIGHT; 3]);
        assert_eq!(be.stats().pinned_weights_evicted_total, 1);
        // `b` lacks one, as it was read last when `c` needed room. Now `a` is passed over, so it makes way.
        assert_eq!([1, 2, 1, 2].map(|i| run(&mut be, i)), [WEIGHT, 0, 0, 0]);
        // Round after round, not each of them lacks one.
        let rounds = [(); 4].map(|()| [0, 1, 2].map(|i| run(&mut be, i)).iter().sum::<u64>());
        assert_eq!(rounds, [2 * WEIGHT, WEIGHT, 2 * WEIGHT, WEIGHT]);
        // Two that take turns.
        be.config.oom_limit_bytes = Some(steps[0].1.arena.total_arena_bytes + 6 * WEIGHT);
        for i in [1, 0, 1] {
            run(&mut be, i);
        }
        assert_eq!([0, 1, 0, 1].map(|i| run(&mut be, i)), [WEIGHT; 4]);
        be.release_tensor(&state).unwrap();
    }

    #[test]
    fn each_plan_holds_exactly_its_arena_and_pinned_weights() {
        let make_plan = |name: &str, rows: usize| {
            let mut r = MemoryWeightResolver::new();
            r.insert_f32("model", format!("{name}.weight"), [16, 16]).unwrap();
            let g = Net::record(
                &[("x", TensorDesc::contiguous([rows, 16], DType::F32))],
                &r,
                |net, ins| net.linear(name, ins[0], 16),
            )
            .unwrap();
            let p = compile_plan_ladder(&g, ExecTarget::CpuRef, &budget()).unwrap().primary().unwrap().clone();
            let i = BTreeMap::from([(g.inputs[0], vec![0u8; rows * 16 * 4])]);
            (g, p, i)
        };
        let (ga, pa, ia) = make_plan("plan_a", 64);
        let (gb, pb, ib) = make_plan("plan_b", 1);

        let mut be = LiveExecBackend::new(Engine::cpu_with_vram_budget(SmArch::Sm120, 64 << 20));
        for n in ["plan_a", "plan_b"] {
            be.insert_weight_f32("model", format!("{n}.weight"), &vec![1.0; 256]);
        }
        execute_plan(&ga, &pa, &mut be, &ia).unwrap();
        execute_plan(&ga, &pa, &mut be, &ia).unwrap();
        assert_eq!(be.stats().pinned_bytes_uploaded_last_run, 0);
        let arena_a = be.allocated_arena_bytes();

        // B1: a smaller plan shrinks the arena to its own size and drops A's weight (#5331).
        execute_plan(&gb, &pb, &mut be, &ib).unwrap();
        let arena_b = usize::try_from(pb.arena.total_arena_bytes).unwrap();
        assert!(arena_b < arena_a);
        assert_eq!((be.allocated_arena_bytes(), be.resident_pinned_weight_count()), (arena_b, 1));
        assert_eq!((be.stats().pinned_weights_evicted_total, be.stats().pinned_bytes_evicted_total), (1, 1024));
        execute_plan(&ga, &pa, &mut be, &ia).unwrap();
        assert_eq!((be.allocated_arena_bytes(), be.stats().pinned_bytes_uploaded_last_run), (arena_a, 1024));

        // Cancellation drain releases the arena and staging but keeps the plan's pinned weights.
        be.drain_ephemeral_keep_pinned();
        assert_eq!((be.allocated_arena_bytes(), be.resident_pinned_weight_count()), (0, 1));
    }

    #[test]
    fn multi_plan_capture_cache_and_require_cuda_refusal() {
        let mut table = GraphSlotTable::new(16);
        let owner = Arc::new(());
        let mut cache = CapturedGraphCache::new(2);
        let (fp_a, fp_b, fp_c) = (GraphFingerprint([1, 0, 0, 0]), GraphFingerprint([2, 0, 0, 0]), GraphFingerprint([3, 0, 0, 0]));
        let (va, vb, vc) = (BTreeMap::from([(wkey("a"), 0xA000)]), BTreeMap::from([(wkey("b"), 0xB000)]), BTreeMap::from([(wkey("c"), 0xC000)]));
        let (la, _) = table.resolve_with_evictions((0xEE01, 1, 0, 0, 1), &Arc::downgrade(&owner), &[], &[]).unwrap();
        let (lb, _) = table.resolve_with_evictions((0xEE01, 1, 0, 0, 2), &Arc::downgrade(&owner), &[], &[]).unwrap();
        let (lc, _) = table.resolve_with_evictions((0xEE01, 1, 0, 0, 3), &Arc::downgrade(&owner), &[], &[]).unwrap();

        let (da, db, dc) = ([0x11u8; 32], [0x22u8; 32], [0x33u8; 32]);
        assert!(cache.insert(CapturedComputeGraph { fingerprint: fp_a, plan_layout_digest: da, arena_va: 0x1000, pinned_vas: va.clone(), places: Places::new(), #[cfg(feature = "cuda")] sites: None, lease: la, last_touch: 0 }).is_empty());
        assert!(cache.insert(CapturedComputeGraph { fingerprint: fp_b, plan_layout_digest: db, arena_va: 0x1000, pinned_vas: vb.clone(), places: Places::new(), #[cfg(feature = "cuda")] sites: None, lease: lb, last_touch: 0 }).is_empty());
        assert_eq!(cache.replayable_slot(fp_a, da, 0x1000, &va, |l| table.is_lease_live(l)), Some(la.slot_idx));
        assert_eq!(cache.replayable_slot(fp_a, [0x99u8; 32], 0x1000, &va, |l| table.is_lease_live(l)), None);
        assert_eq!(cache.replayable_slot(fp_b, db, 0x1000, &vb, |l| table.is_lease_live(l)), Some(lb.slot_idx));
        assert_eq!(cache.replayable_slot(fp_b, db, 0x1000, &BTreeMap::from([(wkey("b"), 0xBEEF)]), |l| table.is_lease_live(l)), None);
        assert_eq!(cache.insert(CapturedComputeGraph { fingerprint: fp_c, plan_layout_digest: dc, arena_va: 0x1000, pinned_vas: vc.clone(), places: Places::new(), #[cfg(feature = "cuda")] sites: None, lease: lc, last_touch: 0 }), vec![la]);
        assert_eq!(cache.retire_referencing_keys(&BTreeSet::from([wkey("b")])), vec![lb]);
        assert_eq!(cache.replayable_slot(fp_c, dc, 0x1000, &vc, |l| table.is_lease_live(l)), Some(lc.slot_idx));

        assert!(matches!(LiveExecBackend::new_cuda(Engine::cpu(SmArch::Sm120)).err(), Some(ExecError::CudaRequired { .. })));
        let mut be = LiveExecBackend::new(Engine::cpu(SmArch::Sm120));
        assert!(matches!(be.set_require_cuda(true), Err(ExecError::CudaRequired { .. })));
        let mut cpu_be = LiveExecBackend::new(Engine::cpu(SmArch::Sm120));
        let g = Net::record(&[("x", TensorDesc::contiguous([1, 4], DType::F32))], &MemoryWeightResolver::new(), |net, ins| net.add(ins[0], ins[0])).unwrap();
        let mut plan = compile_plan_ladder(&g, ExecTarget::CpuRef, &HardwareBudget { usable_vram_bytes: 64 << 20, vram_cap_bytes: None, pcie_h2d_gbps: 25.0, steps: 1, block_compute_ms_hint: 1.0 }).unwrap().primary().unwrap().clone();
        plan.target = ExecTarget::Sm120;
        assert!(matches!(cpu_be.prepare(&g, &plan, 0), Err(ExecError::CudaRequired { .. })));
    }

    #[test]
    fn evict_to_free_bytes_prioritizes_non_model_slots_before_model_blocks() {
        let mut cache: PinnedWeightCache<Vec<u8>> = PinnedWeightCache::new();
        cache.insert(("model".to_owned(), "b0".to_owned()), vec![0u8; 4096], 4096);
        cache.insert(("model".to_owned(), "b1".to_owned()), vec![0u8; 4096], 4096);
        cache.insert(("vae".to_owned(), "dec".to_owned()), vec![0u8; 2048], 2048);
        let (removed, freed) = cache.evict_to_free_bytes(2048);
        assert_eq!(freed, 2048);
        assert_eq!(removed, vec![("vae".to_owned(), "dec".to_owned())]);
        assert!(cache.contains_key(&("model".to_owned(), "b0".to_owned())));
        assert!(cache.contains_key(&("model".to_owned(), "b1".to_owned())));
        // Exceeding non-model budget evicts tail model entry next.
        let (removed2, freed2) = cache.evict_to_free_bytes(4096);
        assert_eq!(freed2, 4096);
        assert_eq!(removed2, vec![("model".to_owned(), "b1".to_owned())]);
        assert!(cache.contains_key(&("model".to_owned(), "b0".to_owned())));
    }
}
