//! Signs that an FFmpeg which a run waits for moves on, for whoever would otherwise take a slow one for a hang.
use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

thread_local! {
    static COUNTED_IN: RefCell<Option<Arc<AtomicU64>>> = const { RefCell::new(None) };
}

/// Counts in `signs` what every FFmpeg gets done that `run` starts on this thread.
pub fn counted_in<T>(signs: &Arc<AtomicU64>, run: impl FnOnce() -> T) -> T {
    struct Before(Option<Arc<AtomicU64>>);
    impl Drop for Before {
        fn drop(&mut self) {
            COUNTED_IN.set(self.0.take());
        }
    }
    let _before = Before(COUNTED_IN.replace(Some(Arc::clone(signs))));
    run()
}

/// Gives the signs of the run on whose thread it was made, on any thread. Outside of one nobody hears them.
#[derive(Clone, Debug)]
pub struct Sign(Option<Arc<AtomicU64>>);

impl Sign {
    pub fn of_this_run() -> Self {
        Self(COUNTED_IN.with_borrow(Clone::clone))
    }

    pub fn give(&self) {
        if let Some(signs) = &self.0 {
            signs.fetch_add(1, Ordering::Release);
        }
    }
}
