//! The current plan's pinned weights and the bounded multi-plan CUDA Graph capture cache for
//! [`super::LiveExecBackend`] (`cr-434` §6).

use std::collections::{BTreeMap, BTreeSet};

#[cfg(any(feature = "cuda", test))]
use crate::exec::graph::{GraphFingerprint, ValId};
#[cfg(any(feature = "cuda", test))]
use crate::engine::GraphSlotLease;

/// Default cap on live captured CUDA Graphs cached per [`super::LiveExecBackend`].
#[cfg(any(feature = "cuda", test))]
/// Without its plan a graph is of no use.
pub(super) const DEFAULT_MAX_CAPTURED_PLANS: usize = crate::exec::executor::DEFAULT_COMPILED_PLAN_CACHE_CAP;
/// The part of the GPU's memory that kept graphs may take: one in so many bytes.
#[cfg(feature = "cuda")]
pub(super) const GRAPHS_PART_OF_MEMORY: u64 = 64;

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
}

/// Pinned resident weights of the current plan; `prepare` evicts every key the next plan does
/// not name, so nothing outlives the plan reservation that sized it (#5331).
pub(super) struct PinnedWeightCache<V> {
    entries: BTreeMap<WeightKey, PinnedEntry<V>>,
    total_bytes: u64,
}

impl<V: PinnedAllocation> Default for PinnedWeightCache<V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V: PinnedAllocation> PinnedWeightCache<V> {
    pub(super) fn new() -> Self {
        Self { entries: BTreeMap::new(), total_bytes: 0 }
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

    pub(super) fn insert(&mut self, key: WeightKey, buf: V, bytes: u64) {
        if self.entries.contains_key(&key) {
            self.retain(|old| old != &key);
        }
        self.entries.insert(key, PinnedEntry { buf, bytes });
        self.total_bytes = self.total_bytes.saturating_add(bytes);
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
            }
        }
        removed.into_iter().collect()
    }

    /// Pick whole allocations, coldest first. Rank a slab by its hottest sibling.
    /// Collect while all references are still alive, before invalidating the graph cache.
    pub(super) fn idle_victims(
        &self,
        target: u64,
        last_use: impl Fn(&WeightKey) -> u64,
    ) -> BTreeSet<WeightKey> {
        if target == 0 {
            return BTreeSet::new();
        }
        #[derive(Default)]
        struct Group<'a> {
            keys: Vec<&'a WeightKey>,
            owners: usize,
            touched: u64,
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
            g.touched = g.touched.max(last_use(key));
            g.bytes = g.bytes.saturating_add(entry.bytes);
        }
        // A separate borrower still pins this allocation. Removing cache entries
        // would cause a reload without releasing the physical slab.
        groups.retain(|g| g.owners == g.keys.len());
        groups.sort_by_key(|g| (g.touched, g.bytes));
        let mut need = target;
        let mut removed = BTreeSet::new();
        for cohort in groups.chunk_by(|a, b| a.touched == b.touched) {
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

    pub(super) fn clear(&mut self) {
        self.entries.clear();
        self.total_bytes = 0;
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
    /// What the driver took for it on the GPU.
    pub(super) bytes: u64,
    #[cfg(feature = "cuda")]
    pub(super) _counted: Option<varena::CountedVram>,
    pub(super) last_touch: u64,
}

/// Captured CUDA Graphs, one per fingerprint. The longest unused leave when they take too much memory.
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

    /// Keeps `entry`, and of the others the last used that fit into `limit` bytes with it.
    pub(super) fn insert(&mut self, mut entry: CapturedComputeGraph, limit: u64) -> Vec<GraphSlotLease> {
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
        while self.entries.len() >= self.max_entries
            || self.entries.values().fold(entry.bytes, |sum, e| sum.saturating_add(e.bytes)) > limit
        {
            let Some(old) = self.take_longest_unused() else { break };
            evicted.push(old.lease);
        }
        self.touch_seq = self.touch_seq.saturating_add(1);
        entry.last_touch = self.touch_seq;
        self.entries.insert(entry.fingerprint, entry);
        evicted
    }

    fn take_longest_unused(&mut self) -> Option<CapturedComputeGraph> {
        let oldest = self
            .entries
            .iter()
            .min_by(|(fa, a), (fb, b)| a.last_touch.cmp(&b.last_touch).then_with(|| fa.cmp(fb)))
            .map(|(fp, _)| *fp)?;
        self.entries.remove(&oldest)
    }

    /// Lets the longest unused go until they held `bytes`, or all. With what they held, at least 1 if any went.
    pub(super) fn give_back(&mut self, bytes: u64) -> (Vec<GraphSlotLease>, u64) {
        let (mut left, mut held) = (Vec::new(), 0u64);
        while held < bytes
            && let Some(old) = self.take_longest_unused()
        {
            left.push(old.lease);
            held = held.saturating_add(old.bytes.max(1));
        }
        (left, held)
    }

    pub(super) fn last_touch_of(&self, key: &WeightKey) -> u64 {
        self.entries.values()
            .filter(|g| g.pinned_vas.contains_key(key))
            .map(|g| g.last_touch)
            .max()
            .unwrap_or_default()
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
    use crate::exec::cuda_backend::LiveExecBackend;
    use crate::exec::executor::{ExecBackend, ExecError, execute_plan};
    use crate::exec::graph::{DType, TensorDesc};
    use crate::exec::kernels::ExecTarget;
    use crate::exec::planner::{HardwareBudget, compile_plan_ladder};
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
        let last_use = |key: &WeightKey| if key.1 == "q" { 9 } else { 0 };
        assert!(cache.idle_victims(0, last_use).is_empty());
        assert_eq!(cache.idle_victims(2, last_use), BTreeSet::from([wkey("cold")]));
        assert_eq!(cache.idle_victims(4, last_use), BTreeSet::from([wkey("v")]));
        assert_eq!(cache.idle_victims(u64::MAX, last_use),
            BTreeSet::from([wkey("cold"), wkey("v")]));
        drop(slab);
        assert_eq!(cache.idle_victims(5, last_use),
            BTreeSet::from([wkey("cold"), wkey("v")]));
        let victims = cache.idle_victims(7, last_use);
        assert!(victims.contains(&wkey("q")) && victims.contains(&wkey("k")));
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
            let b = HardwareBudget {
                usable_vram_bytes: 64 << 20,
                vram_cap_bytes: None,
                pcie_h2d_gbps: 25.0,
                steps: 1,
                block_compute_ms_hint: 1.0,
            };
            let p = compile_plan_ladder(&g, ExecTarget::CpuRef, &b).unwrap().plans.remove(0);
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
        let mut cache = CapturedGraphCache::new(DEFAULT_MAX_CAPTURED_PLANS);
        let (fp_a, fp_b, fp_c) = (GraphFingerprint([1, 0, 0, 0]), GraphFingerprint([2, 0, 0, 0]), GraphFingerprint([3, 0, 0, 0]));
        let (va, vb, vc) = (BTreeMap::from([(wkey("a"), 0xA000)]), BTreeMap::from([(wkey("b"), 0xB000)]), BTreeMap::from([(wkey("c"), 0xC000)]));
        let (la, _) = table.resolve_with_evictions((0xEE01, 1, 0, 0, 1), &Arc::downgrade(&owner), &[], &[]).unwrap();
        let (lb, _) = table.resolve_with_evictions((0xEE01, 1, 0, 0, 2), &Arc::downgrade(&owner), &[], &[]).unwrap();
        let (lc, _) = table.resolve_with_evictions((0xEE01, 1, 0, 0, 3), &Arc::downgrade(&owner), &[], &[]).unwrap();

        let (da, db, dc) = ([0x11u8; 32], [0x22u8; 32], [0x33u8; 32]);
        assert!(cache.insert(CapturedComputeGraph { fingerprint: fp_a, plan_layout_digest: da, arena_va: 0x1000, pinned_vas: va.clone(), places: Places::new(), #[cfg(feature = "cuda")] sites: None, lease: la, bytes: 40, #[cfg(feature = "cuda")] _counted: None, last_touch: 0 }, 100).is_empty());
        assert!(cache.insert(CapturedComputeGraph { fingerprint: fp_b, plan_layout_digest: db, arena_va: 0x1000, pinned_vas: vb.clone(), places: Places::new(), #[cfg(feature = "cuda")] sites: None, lease: lb, bytes: 40, #[cfg(feature = "cuda")] _counted: None, last_touch: 0 }, 100).is_empty());
        assert_eq!(cache.replayable_slot(fp_a, da, 0x1000, &va, |l| table.is_lease_live(l)), Some(la.slot_idx));
        assert_eq!(cache.replayable_slot(fp_a, [0x99u8; 32], 0x1000, &va, |l| table.is_lease_live(l)), None);
        assert_eq!(cache.replayable_slot(fp_b, db, 0x1000, &vb, |l| table.is_lease_live(l)), Some(lb.slot_idx));
        assert_eq!(cache.replayable_slot(fp_b, db, 0x1000, &BTreeMap::from([(wkey("b"), 0xBEEF)]), |l| table.is_lease_live(l)), None);
        assert_eq!(cache.insert(CapturedComputeGraph { fingerprint: fp_c, plan_layout_digest: dc, arena_va: 0x1000, pinned_vas: vc.clone(), places: Places::new(), #[cfg(feature = "cuda")] sites: None, lease: lc, bytes: 40, #[cfg(feature = "cuda")] _counted: None, last_touch: 0 }, 100), vec![la]);
        // Room for 40 bytes takes the longest unused one, room for more the other too.
        assert_eq!(cache.give_back(0), (vec![], 0));
        assert_eq!(cache.give_back(40), (vec![lb], 40));
        assert_eq!(cache.give_back(100), (vec![lc], 40));
        for (fp, digest, vas, lease) in [(fp_b, db, &vb, lb), (fp_c, dc, &vc, lc)] {
            cache.insert(CapturedComputeGraph { fingerprint: fp, plan_layout_digest: digest, arena_va: 0x1000, pinned_vas: vas.clone(), places: Places::new(), #[cfg(feature = "cuda")] sites: None, lease, bytes: 40, #[cfg(feature = "cuda")] _counted: None, last_touch: 0 }, 100);
        }
        assert_eq!(cache.retire_referencing_keys(&BTreeSet::from([wkey("b")])), vec![lb]);
        assert_eq!(cache.replayable_slot(fp_c, dc, 0x1000, &vc, |l| table.is_lease_live(l)), Some(lc.slot_idx));

        assert!(matches!(LiveExecBackend::new_cuda(Engine::cpu(SmArch::Sm120)).err(), Some(ExecError::CudaRequired { .. })));
        let mut be = LiveExecBackend::new(Engine::cpu(SmArch::Sm120));
        assert!(matches!(be.set_require_cuda(true), Err(ExecError::CudaRequired { .. })));
        let mut cpu_be = LiveExecBackend::new(Engine::cpu(SmArch::Sm120));
        let g = Net::record(&[("x", TensorDesc::contiguous([1, 4], DType::F32))], &MemoryWeightResolver::new(), |net, ins| net.add(ins[0], ins[0])).unwrap();
        let mut plan = compile_plan_ladder(&g, ExecTarget::CpuRef, &HardwareBudget { usable_vram_bytes: 64 << 20, vram_cap_bytes: None, pcie_h2d_gbps: 25.0, steps: 1, block_compute_ms_hint: 1.0 }).unwrap().plans.remove(0);
        plan.target = ExecTarget::Sm120;
        assert!(matches!(cpu_be.prepare(&g, &plan), Err(ExecError::CudaRequired { .. })));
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
