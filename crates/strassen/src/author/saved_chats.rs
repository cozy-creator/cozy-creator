//! What saved chats have of models that made way for another one (cr-663). A model that leaves the card takes its chats' state with it, and
//! if it's let go, that would be gone: the next question of a long chat would read all of it again, which takes longer than all else. So a
//! session leaves its saved chats here, in the RAM of this process, and has them back at its next question; so does a later one with the
//! same weights.
//!
//! They're the first to go when RAM is short, as they can be read again: the older point of a chat that has been saved again since, then the
//! one used longest ago. They're in page-locked RAM only, never in a file, and go when their project is locked.
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, Mutex, MutexGuard, Once},
};

use super::{
    llm::{CachedPrefixEntry, ModelState},
    session::matches_project,
};
use crate::exec::{
    copies_ahead,
    tensor_store::{InRam, now},
};

/// A saved chat without its model.
pub(crate) struct Chat {
    /// Without its tokens and its state.
    pub entry: CachedPrefixEntry,
    /// Which of [`Left::tensors`] its tokens are.
    pub tokens: u64,
    /// Which of them it has. Several can have the same.
    pub state: ModelState<u64>,
    /// A later point of the same chat is saved too, and its next question goes on from that.
    pub earlier: bool,
}

/// The saved chats one session left at once.
pub(crate) struct Left {
    /// The weights that read them ([`super::weights::CheckpointWeightStore::content`]).
    pub weights: [u8; 32],
    pub chats: Vec<Chat>,
    pub tensors: BTreeMap<u64, InRam>,
}

impl Left {
    /// Lets go of the tensors that no chat has any more, and says how many bytes those were.
    fn lets_go(&mut self) -> usize {
        let had: BTreeSet<u64> = self.chats.iter().flat_map(|chat| chat.state.values().copied().chain([chat.tokens])).collect();
        self.tensors.extract_if(.., |id, _| !had.contains(id)).map(|(_, tensor)| tensor.len()).sum()
    }

    /// The next to go is the first: those of which a later point is there, then the one used longest ago.
    fn next(&self) -> Option<(bool, u64)> {
        self.chats.first().map(Chat::goes)
    }
}

impl Chat {
    fn goes(&self) -> (bool, u64) {
        (!self.earlier, self.entry.last_used_seq)
    }
}

static LEFT: Mutex<Vec<Left>> = Mutex::new(Vec::new());
/// Projects that were locked or deleted, and when, as [`now`] counts.
static GONE: Mutex<BTreeMap<String, u64>> = Mutex::new(BTreeMap::new());

fn held<T>(what: &'static Mutex<T>) -> MutexGuard<'static, T> {
    what.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Whether the chat's project was locked since it was used. A model that was busy with another project then didn't hear of it.
pub(crate) fn is_gone(chat: &CachedPrefixEntry) -> bool {
    held(&GONE).iter().any(|(project, at)| chat.last_used_seq < *at && matches_project(chat.authority_scope.as_deref(), project))
}

/// From the first of them on they make way when RAM is short.
pub(crate) fn make_way() {
    static GIVES_WAY: Once = Once::new();
    GIVES_WAY.call_once(|| varena::global_pinned_host_budget().gives_way(drop_saved_chats));
}

pub(crate) fn leave(mut left: Left) {
    make_way();
    let mut all = held(&LEFT);
    left.chats.retain(|chat| !is_gone(&chat.entry));
    left.chats.sort_by_key(Chat::goes);
    left.lets_go();
    if !left.chats.is_empty() {
        all.push(left);
    }
}

pub(crate) fn is_empty() -> bool {
    held(&LEFT).is_empty()
}

/// What sessions with these weights left. It's here no more.
pub(crate) fn take(weights: &[u8; 32]) -> Vec<Left> {
    held(&LEFT).extract_if(.., |left| left.weights == *weights).collect()
}

/// How much RAM they take, with the [copies](copies_ahead) of those whose model is still on the card.
pub fn saved_chats_bytes() -> u64 {
    let left: usize = held(&LEFT).iter().flat_map(|left| left.tensors.values()).map(InRam::len).sum();
    (left + copies_ahead::bytes()) as u64
}

/// Drops them until `bytes` are free or none is left: copies first, then earlier points, then the one used longest ago. Returns how many are.
pub fn drop_saved_chats(bytes: usize) -> usize {
    let began = std::time::Instant::now();
    let mut freed = copies_ahead::free(bytes);
    let mut all = held(&LEFT);
    while freed < bytes && let Some(at) = (0..all.len()).min_by_key(|&at| all[at].next()) {
        all[at].chats.remove(0);
        freed += all[at].lets_go();
        if all[at].chats.is_empty() {
            all.remove(at);
        }
    }
    if freed > 0 {
        // Else the allocator keeps it for a while, and the computer has no more free RAM than before.
        platform::heap::give_back();
        tracing::info!(mib = freed >> 20, took_ms = began.elapsed().as_millis(), "saved chats made way in RAM");
    }
    freed
}

/// Drops those of `project`, and has a session that is busy now drop its own once it's done. Returns how many chats went.
pub fn forget_saved_chats(project: &str) -> usize {
    held(&GONE).insert(project.to_owned(), now());
    // Whose they are isn't noted, and any can be made again.
    let copies = copies_ahead::free(usize::MAX);
    let mut gone = 0;
    held(&LEFT).retain_mut(|left| {
        let had = left.chats.len();
        left.chats.retain(|chat| !matches_project(chat.entry.authority_scope.as_deref(), project));
        gone += had - left.chats.len();
        left.lets_go();
        !left.chats.is_empty()
    });
    if gone > 0 || copies > 0 {
        platform::heap::give_back();
    }
    gone
}

/// Leaves a chat of `project` with `bytes` of state, as a session does.
#[cfg(any(test, feature = "test-hooks"))]
pub fn leave_a_chat(project: &str, bytes: usize) {
    let tensor = InRam::for_test(bytes, varena::global_pinned_host_budget()).expect("RAM for a chat");
    let entry = CachedPrefixEntry { authority_scope: Some(format!("project:{project}:chat")), last_used_seq: now(), ..Default::default() };
    let chat = Chat { entry, tokens: 1, state: ModelState::of_one(1), earlier: false };
    leave(Left { weights: [0; 32], chats: vec![chat], tensors: BTreeMap::from([(1, tensor)]) });
}

type Told = Arc<dyn Fn() + Send + Sync>;
static WHEN_COPIED: Mutex<Option<Told>> = Mutex::new(None);

/// `told` is called once [copies](copies_ahead) were made, which show in [`saved_chats_bytes`]; the latest replaces any earlier.
pub fn when_chats_are_copied(told: Option<Told>) {
    *held(&WHEN_COPIED) = told;
}

/// From a thread of its own: who is told may need what others hold while they wait for this one.
pub fn chats_are_copied() {
    let told = held(&WHEN_COPIED).clone();
    if let Some(told) = told {
        let _ = std::thread::Builder::new().name("cozy-chats-copied".into()).spawn(move || told());
    }
}
