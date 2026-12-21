//! Cross-plan LRU pinned-weight residency, high-water arena sizing, and bounded multi-plan
//! CUDA Graph capture cache for [`super::LiveExecBackend`] (`cr-434` §6).

use std::collections::{BTreeMap, BTreeSet};

#[cfg(any(feature = "cuda", test))]
use crate::exec::graph::GraphFingerprint;
#[cfg(any(feature = "cuda", test))]
use crate::v1::engine::GraphSlotLease;

/// Default cap on live captured CUDA Graphs cached per [`super::LiveExecBackend`].
#[cfg(any(feature = "cuda", test))]
pub(super) const DEFAULT_MAX_CAPTURED_PLANS: usize = 8;

/// Canonical `(slot, key)` identifier for a pinned weight tensor.
pub(super) type WeightKey = (String, String);

pub(super) struct PinnedEntry<V> {
    pub(super) buf: V,
    pub(super) bytes: u64,
    last_touch: u64,
}

/// Cross-plan LRU cache of pinned resident weights. Keeps weights from earlier plans resident
/// while `retained_pinned + needed_new_pinned + plan_arena_and_ring <= budget_limit`.
pub(super) struct PinnedWeightCache<V> {
    entries: BTreeMap<WeightKey, PinnedEntry<V>>,
    total_bytes: u64,
    touch_seq: u64,
}

impl<V> Default for PinnedWeightCache<V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V> PinnedWeightCache<V> {
    pub(super) fn new() -> Self {
        Self { entries: BTreeMap::new(), total_bytes: 0, touch_seq: 0 }
    }

    #[inline] pub(super) fn len(&self) -> usize { self.entries.len() }
    #[inline] pub(super) fn total_bytes(&self) -> u64 { self.total_bytes }
    #[inline] pub(super) fn contains_key(&self, key: &WeightKey) -> bool { self.entries.contains_key(key) }
    #[inline] pub(super) fn get(&self, key: &WeightKey) -> Option<&V> { self.entries.get(key).map(|e| &e.buf) }
    #[inline] pub(super) fn entry_bytes(&self, key: &WeightKey) -> Option<u64> { self.entries.get(key).map(|e| e.bytes) }

    #[cfg(feature = "cuda")]
    pub(super) fn keys_any(&self, mut pred: impl FnMut(&WeightKey) -> bool) -> bool {
        self.entries.keys().any(|k| pred(k))
    }

    pub(super) fn touch(&mut self, key: &WeightKey) {
        if let Some(entry) = self.entries.get_mut(key) {
            self.touch_seq = self.touch_seq.saturating_add(1);
            entry.last_touch = self.touch_seq;
        }
    }

    pub(super) fn insert(&mut self, key: WeightKey, buf: V, bytes: u64) {
        self.touch_seq = self.touch_seq.saturating_add(1);
        let entry = PinnedEntry { buf, bytes, last_touch: self.touch_seq };
        if let Some(old) = self.entries.insert(key, entry) {
            self.total_bytes = self.total_bytes.saturating_sub(old.bytes);
        }
        self.total_bytes = self.total_bytes.saturating_add(bytes);
    }

    pub(super) fn remove(&mut self, key: &WeightKey) -> Option<PinnedEntry<V>> {
        let old = self.entries.remove(key)?;
        self.total_bytes = self.total_bytes.saturating_sub(old.bytes);
        Some(old)
    }

    pub(super) fn retain(&mut self, mut keep: impl FnMut(&WeightKey) -> bool) -> Vec<WeightKey> {
        let removed: Vec<WeightKey> = self.entries.keys().filter(|k| !keep(k)).cloned().collect();
        for key in &removed {
            let _ = self.remove(key);
        }
        removed
    }

    pub(super) fn clear(&mut self) {
        self.entries.clear();
        self.total_bytes = 0;
    }

    /// Select oldest-first non-required keys to evict so
    /// `retained_pinned + needed_new_pinned + plan_arena_and_ring <= budget_limit`.
    pub(super) fn select_lru_evictions(
        &self,
        required: &BTreeSet<WeightKey>,
        needed_new_pinned_bytes: u64,
        plan_arena_and_ring_bytes: u64,
        budget_limit: u64,
    ) -> Vec<WeightKey> {
        let mut projected = self
            .total_bytes
            .saturating_add(needed_new_pinned_bytes)
            .saturating_add(plan_arena_and_ring_bytes);
        if projected <= budget_limit {
            return Vec::new();
        }
        let mut candidates: Vec<(u64, WeightKey, u64)> = self
            .entries
            .iter()
            .filter(|(k, _)| !required.contains(*k))
            .map(|(k, e)| (e.last_touch, k.clone(), e.bytes))
            .collect();
        candidates.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let mut evict = Vec::new();
        for (_, key, bytes) in candidates {
            evict.push(key);
            projected = projected.saturating_sub(bytes);
            if projected <= budget_limit {
                break;
            }
        }
        evict
    }

    pub(super) fn evict_keys(&mut self, keys: &[WeightKey]) -> u64 {
        keys.iter()
            .filter_map(|k| self.remove(k))
            .fold(0u64, |acc, e| acc.saturating_add(e.bytes))
    }

    #[cfg(any(feature = "cuda", test))]
    pub(super) fn evict_all_non_required(
        &mut self,
        required: &BTreeSet<WeightKey>,
    ) -> (Vec<WeightKey>, u64) {
        let keys: Vec<WeightKey> = self
            .entries
            .keys()
            .filter(|k| !required.contains(*k))
            .cloned()
            .collect();
        let freed = self.evict_keys(&keys);
        (keys, freed)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ArenaResizeAction {
    Keep,
    Grow(usize),
    Shrink(usize),
}

/// Keep the activation arena at high-water mark across smaller plans; only grow when required or
/// shrink when the oversized arena itself would exceed `budget_limit`.
pub(super) fn plan_arena_resize(
    current_bytes: usize,
    required_bytes: usize,
    ring_bytes: u64,
    required_pinned_bytes: u64,
    non_evictable_bytes: u64,
    budget_limit: u64,
) -> ArenaResizeAction {
    if current_bytes < required_bytes {
        return ArenaResizeAction::Grow(required_bytes);
    }
    if current_bytes > required_bytes {
        let floor = (current_bytes as u64)
            .saturating_add(ring_bytes)
            .saturating_add(required_pinned_bytes)
            .saturating_add(non_evictable_bytes);
        if floor > budget_limit {
            return ArenaResizeAction::Shrink(required_bytes);
        }
    }
    ArenaResizeAction::Keep
}

#[cfg(any(feature = "cuda", test))]
pub(super) struct CapturedComputeGraph {
    pub(super) fingerprint: GraphFingerprint,
    pub(super) arena_va: u64,
    pub(super) pinned_vas: BTreeMap<WeightKey, u64>,
    pub(super) lease: GraphSlotLease,
    pub(super) last_touch: u64,
}

/// Bounded per-fingerprint LRU cache of captured CUDA Graphs (`DEFAULT_MAX_CAPTURED_PLANS`).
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

    pub(super) fn replayable_slot(
        &mut self,
        fingerprint: GraphFingerprint,
        arena_va: u64,
        pinned_vas: &BTreeMap<WeightKey, u64>,
        lease_live: impl Fn(GraphSlotLease) -> bool,
    ) -> Option<usize> {
        let entry = self.entries.get_mut(&fingerprint)?;
        if entry.arena_va == arena_va && entry.pinned_vas == *pinned_vas && lease_live(entry.lease)
        {
            self.touch_seq = self.touch_seq.saturating_add(1);
            entry.last_touch = self.touch_seq;
            Some(entry.lease.slot_idx)
        } else {
            None
        }
    }

    pub(super) fn take_entry(&mut self, fingerprint: GraphFingerprint) -> Option<GraphSlotLease> {
        self.entries.remove(&fingerprint).map(|e| e.lease)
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
    use crate::exec::cuda_backend::LiveExecBackend;
    use crate::exec::executor::{ExecBackend, ExecError, execute_plan};
    use crate::exec::graph::{DType, TensorDesc};
    use crate::exec::kernels::ExecTarget;
    use crate::exec::planner::{HardwareBudget, compile_plan_ladder};
    use crate::v1::engine::{Engine, GraphSlotTable};
    use std::sync::Arc;

    fn wkey(name: &str) -> WeightKey {
        ("model".to_owned(), name.to_owned())
    }

    #[test]
    fn cross_plan_lru_retention_high_water_arena_and_cancel_preserve_pinned() {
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
        let (ga, pa, ia) = make_plan("plan_a", 4);
        let (gb, pb, ib) = make_plan("plan_b", 1);
        let (gc, pc, ic) = make_plan("plan_c", 1);

        let mut warm = LiveExecBackend::new(Engine::cpu_with_vram_budget(SmArch::Sm120, 64 << 20));
        for n in ["plan_a", "plan_b", "plan_c"] {
            warm.insert_weight_f32("model", format!("{n}.weight"), &vec![1.0; 256]);
        }
        execute_plan(&ga, &pa, &mut warm, &ia).unwrap();
        let hw_arena = warm.allocated_arena_bytes();
        execute_plan(&gb, &pb, &mut warm, &ib).unwrap();
        assert_eq!((warm.resident_pinned_weight_count(), warm.allocated_arena_bytes()), (2, hw_arena));
        execute_plan(&ga, &pa, &mut warm, &ia).unwrap();
        assert_eq!((warm.stats().pinned_bytes_uploaded_last_run, warm.stats().pinned_weights_evicted_total), (0, 0));

        // Cancellation drain releases ephemeral arena/staging without evicting shared pinned weights.
        warm.drain_ephemeral_keep_pinned();
        assert_eq!((warm.allocated_arena_bytes(), warm.resident_pinned_weight_count()), (0, 2));

        // Tight budget (arena + 2 weights = hw_arena + 2048 B): A -> B -> A -> C evicts only LRU B.
        let mut tight = LiveExecBackend::new(Engine::cpu_with_vram_budget(
            SmArch::Sm120,
            (hw_arena as u64) + 2048,
        ));
        for n in ["plan_a", "plan_b", "plan_c"] {
            tight.insert_weight_f32("model", format!("{n}.weight"), &vec![1.0; 256]);
        }
        execute_plan(&ga, &pa, &mut tight, &ia).unwrap();
        execute_plan(&gb, &pb, &mut tight, &ib).unwrap();
        execute_plan(&ga, &pa, &mut tight, &ia).unwrap();
        execute_plan(&gc, &pc, &mut tight, &ic).unwrap();
        assert_eq!((tight.stats().pinned_weights_evicted_total, tight.stats().pinned_bytes_evicted_total), (1, 1024));
        execute_plan(&ga, &pa, &mut tight, &ia).unwrap();
        assert_eq!(tight.stats().pinned_bytes_uploaded_last_run, 0);
        assert_eq!(plan_arena_resize(4096, 1024, 0, 2048, 0, 4096), ArenaResizeAction::Shrink(1024));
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

        assert!(cache.insert(CapturedComputeGraph { fingerprint: fp_a, arena_va: 0x1000, pinned_vas: va.clone(), lease: la, last_touch: 0 }).is_empty());
        assert!(cache.insert(CapturedComputeGraph { fingerprint: fp_b, arena_va: 0x1000, pinned_vas: vb.clone(), lease: lb, last_touch: 0 }).is_empty());
        assert_eq!(cache.replayable_slot(fp_a, 0x1000, &va, |l| table.is_lease_live(l)), Some(la.slot_idx));
        assert_eq!(cache.replayable_slot(fp_b, 0x1000, &vb, |l| table.is_lease_live(l)), Some(lb.slot_idx));
        assert_eq!(cache.replayable_slot(fp_b, 0x1000, &BTreeMap::from([(wkey("b"), 0xBEEF)]), |l| table.is_lease_live(l)), None);
        assert_eq!(cache.insert(CapturedComputeGraph { fingerprint: fp_c, arena_va: 0x1000, pinned_vas: vc.clone(), lease: lc, last_touch: 0 }), vec![la]);
        assert_eq!(cache.retire_referencing_keys(&BTreeSet::from([wkey("b")])), vec![lb]);
        assert_eq!(cache.replayable_slot(fp_c, 0x1000, &vc, |l| table.is_lease_live(l)), Some(lc.slot_idx));

        assert!(matches!(LiveExecBackend::new_cuda(Engine::cpu(SmArch::Sm120)).err(), Some(ExecError::CudaRequired { .. })));
        let mut be = LiveExecBackend::new(Engine::cpu(SmArch::Sm120));
        assert!(matches!(be.set_require_cuda(true), Err(ExecError::CudaRequired { .. })));
        let mut cpu_be = LiveExecBackend::new(Engine::cpu(SmArch::Sm120));
        let g = Net::record(&[("x", TensorDesc::contiguous([1, 4], DType::F32))], &MemoryWeightResolver::new(), |net, ins| net.add(ins[0], ins[0])).unwrap();
        let mut plan = compile_plan_ladder(&g, ExecTarget::CpuRef, &HardwareBudget { usable_vram_bytes: 64 << 20, vram_cap_bytes: None, pcie_h2d_gbps: 25.0, steps: 1, block_compute_ms_hint: 1.0 }).unwrap().plans.remove(0);
        plan.target = ExecTarget::Sm120;
        assert!(matches!(cpu_be.prepare(&g, &plan), Err(ExecError::CudaRequired { .. })));
    }
}
