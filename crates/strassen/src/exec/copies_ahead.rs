//! Copies in RAM of what saved chats have on the card (cr-663). A model that makes way for another one has to bring its chats' state into RAM
//! first, about a second for 4 GB, and the other waits for it. So that is done before, while nothing waits, and then only the card's side
//! is dropped. A copy is worth nothing by itself: it's the first to go when RAM is short, and all of them go when a project is locked.
use std::{
    collections::BTreeMap,
    sync::{Mutex, MutexGuard},
};

use super::tensor_store::InRam;

/// By their store and tensor.
static COPIES: Mutex<BTreeMap<(u64, u64), InRam>> = Mutex::new(BTreeMap::new());

fn copies() -> MutexGuard<'static, BTreeMap<(u64, u64), InRam>> {
    COPIES.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

pub(crate) fn keep(of: (u64, u64), copy: InRam) {
    copies().insert(of, copy);
}

pub(crate) fn take(of: (u64, u64)) -> Option<InRam> {
    copies().remove(&of)
}

pub(crate) fn has(of: (u64, u64)) -> bool {
    copies().contains_key(&of)
}

/// Drops those of the store's tensors that it hasn't any more.
pub(crate) fn keep_only(store: u64, has: impl Fn(u64) -> bool) {
    copies().retain(|&(of, tensor), _| of != store || has(tensor));
}

pub(crate) fn bytes() -> usize {
    copies().values().map(InRam::len).sum()
}

/// Drops some until `bytes` are free or none is left. Returns how many are.
pub(crate) fn free(bytes: usize) -> usize {
    let (mut copies, mut freed) = (copies(), 0);
    while freed < bytes && let Some((_, copy)) = copies.pop_last() {
        freed += copy.len();
    }
    freed
}
