//! Cancellation belongs to the invoking worker lane, never a reusable engine or plan.
use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use super::ExecError;

thread_local! {
    static ACTIVE: RefCell<Option<Arc<AtomicBool>>> = const { RefCell::new(None) };
}

/// Run one synchronous invocation with the worker's existing cancellation flag.
///
/// The worker owns the call stack until `run` returns. An IPC reader can set the flag
/// concurrently. A nested invocation temporarily installs its own flag. Neither a
/// spawned thread nor a future inherits this scope. Bind its flag on its execution
/// thread instead. The scope is restored on errors and panic unwinding too.
pub fn with_request_cancellation<T>(flag: Arc<AtomicBool>, run: impl FnOnce() -> T) -> T {
    struct Restore(Option<Arc<AtomicBool>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            ACTIVE.set(self.0.take());
        }
    }

    let _restore = Restore(ACTIVE.replace(Some(flag)));
    run()
}

#[inline]
pub(super) fn requested() -> bool {
    ACTIVE.with_borrow(|active| active.as_ref().is_some_and(|f| f.load(Ordering::Acquire)))
}

#[inline]
pub(super) fn check() -> Result<(), ExecError> {
    if requested() {
        Err(ExecError::Cancelled)
    } else {
        Ok(())
    }
}

/// `run` for another thread, where it stops with this thread's invocation.
#[cfg(feature = "cuda")]
pub(super) fn carried<T>(run: impl FnOnce() -> T) -> impl FnOnce() -> T {
    let flag = ACTIVE.with_borrow(Clone::clone);
    move || match flag {
        Some(flag) => with_request_cancellation(flag, run),
        None => run(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_request_restores_parent_flag_even_after_unwind() {
        let parent = Arc::new(AtomicBool::new(true));
        with_request_cancellation(parent, || {
            assert_eq!(check(), Err(ExecError::Cancelled));
            with_request_cancellation(Arc::new(AtomicBool::new(false)), || check().unwrap());
            assert_eq!(check(), Err(ExecError::Cancelled));
            let panic = std::panic::catch_unwind(|| {
                with_request_cancellation(Arc::new(AtomicBool::new(false)), || {
                    check().unwrap();
                    panic!("abort child");
                });
            });
            assert!(panic.is_err());
            assert_eq!(check(), Err(ExecError::Cancelled));
            std::thread::spawn(check).join().unwrap().unwrap();
        });
        check().unwrap();
    }
}
