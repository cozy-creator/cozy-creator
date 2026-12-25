//! What stands last on each CUDA stream.
//!
//! A kernel may start before the previous one has ended, but only right after a kernel that is known to allow it
//! (`cr-522`). Everything else put on a stream goes through [`other_work`], and what isn't known counts as other work.

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, PoisonError};

/// Per stream: whether such a kernel stands last. The inner lock is held while work goes in, so nothing gets between.
static STREAMS: LazyLock<Mutex<HashMap<u64, Arc<Mutex<bool>>>>> = LazyLock::new(Mutex::default);

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn tail(stream: u64) -> Arc<Mutex<bool>> {
    lock(&STREAMS).entry(stream).or_default().clone()
}

/// Puts a copy, an event, a graph, another library's call or an unknown kernel on `stream`.
pub fn other_work<R>(stream: u64, enqueue: impl FnOnce() -> R) -> R {
    let tail = tail(stream);
    let mut kernel_last = lock(&tail);
    *kernel_last = false;
    enqueue()
}

/// Puts kernels on `stream`. `launch` is told whether a kernel stands last there, and says whether one does now.
pub fn launch<R>(stream: u64, launch: impl FnOnce(bool) -> (R, bool)) -> R {
    let tail = tail(stream);
    let mut kernel_last = lock(&tail);
    let (result, now) = launch(std::mem::replace(&mut *kernel_last, false));
    // 0, 1 and 2 are the default streams, which other libraries use without asking
    *kernel_last = now && stream > 2;
    result
}

/// For a stream that is about to be destroyed: its handle may come back.
pub fn forget(stream: u64) {
    lock(&STREAMS).remove(&stream);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_kernel_right_after_a_kernel_may_start_early() {
        let kernel = |stream| launch(stream, |after_kernel| (after_kernel, true));
        let (a, b) = (0x7f00_0000_1000, 0x7f00_0000_2000);
        assert!(!kernel(a), "nothing is known about a new stream");
        assert!(kernel(a));
        assert!(!kernel(b), "each stream has its own");
        other_work(a, || ());
        assert!(!kernel(a) && kernel(a));
        launch(a, |_| ((), false)); // failed, or launched nothing after other work
        assert!(!kernel(a) && kernel(a));
        forget(a);
        assert!(!kernel(a), "a destroyed stream's handle comes back clean");
        assert!(!kernel(0) && !kernel(0));
        forget(a);
        forget(b);
    }
}
