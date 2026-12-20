//! In-process RAII GC pins ([`StorePin`]) acquired atomically under `gc_read` during blob
//! admission or commit (`Store::put_pinned`, `Admission::finish_pinned`, `Partial::commit_pinned`,
//! `Store::pin_if_present`). Backed by [`super::retention::Hold`] inside [`super::writer::LeaseGate`]
//! so `collect`, `remove_cached_model`, `retire_objects`, `room`, and `reuse` all mark pinned
//! digests as live roots, while `Drop` only locks the leaf `leases` mutex (zero deadlock risk).

use std::collections::BTreeSet;
use std::sync::Arc;

use super::retention::Hold;
use super::Store;

/// RAII in-process GC pin keeping digests rooted against GC and eviction until dropped.
#[must_use = "dropping StorePin immediately releases GC protection for the pinned digest(s)"]
#[derive(Debug)]
pub struct StorePin {
    hold: Arc<Hold>,
    digests: BTreeSet<String>,
    store_key: usize,
}

impl StorePin {
    pub(super) fn new_locked(store: &Store, digests: impl IntoIterator<Item = String>) -> Self {
        let digests: BTreeSet<String> = digests.into_iter().collect();
        let hold = Hold::new_locked(store, digests.iter().cloned());
        Self { hold, digests, store_key: store.pin_scope_key() }
    }

    pub fn digests(&self) -> &BTreeSet<String> { &self.digests }
    pub fn contains(&self, sha256: &str) -> bool { self.digests.contains(sha256) }

    /// Merges `other`'s digests into `self` with zero unpinned gap (extends `self`'s hold before
    /// `other`'s hold drops). Both pins must belong to the same `Store`.
    pub fn absorb(&mut self, other: StorePin) {
        let StorePin { hold: other_hold, digests: other_digests, store_key } = other;
        assert_eq!(self.store_key, store_key, "StorePin::absorb requires pins from the same Store");
        let _ = self.hold.extend(other_digests.iter().cloned());
        self.digests.extend(other_digests);
        drop(other_hold);
    }

    pub fn into_hold(self) -> Arc<Hold> { self.hold }
}
