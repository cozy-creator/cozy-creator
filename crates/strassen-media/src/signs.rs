//! Signs that an FFmpeg which a run waits for gets on, for whoever would otherwise take a slow one for a hang: each frame that it takes, and
//! each second in which it moves bytes. One that waits gives none, nor does one that is only busy.
use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(feature = "ffmpeg")]
use std::{
    io,
    process::{Child, Command, Output},
    sync::mpsc::{self, RecvTimeoutError, Sender},
};

#[cfg(feature = "ffmpeg")]
use platform::{
    liveness::SAMPLE_INTERVAL,
    process::{meter, spawn_without_huge_pages},
};

thread_local! {
    static COUNTED_IN: RefCell<Option<Arc<AtomicU64>>> = const { RefCell::new(None) };
}

/// Counts in `signs` what every FFmpeg gives that `run` starts on this thread.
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

/// Gives the signs of the run on whose thread it was made, on any thread.
#[derive(Clone, Debug)]
pub struct Sign(Arc<AtomicU64>);

impl Sign {
    /// `None` outside of a run, where nobody would hear them.
    pub fn of_this_run() -> Option<Self> {
        COUNTED_IN.with_borrow(Clone::clone).map(Self)
    }

    pub fn give(&self) {
        self.0.fetch_add(1, Ordering::Release);
    }
}

/// Watches a process until it is dropped.
#[cfg(feature = "ffmpeg")]
#[must_use]
pub struct Watch(#[expect(dead_code, reason = "dropped, it ends the watching thread")] Option<Sender<()>>);

/// Starts an FFmpeg or FFprobe, watched. `x264` asks for huge pages, which can hold it up for minutes before its first frame (cr-656).
#[cfg(feature = "ffmpeg")]
pub fn start(cmd: &mut Command) -> io::Result<(Child, Watch)> {
    let child = spawn_without_huge_pages(cmd)?;
    let watch = watch(&child);
    Ok((child, watch))
}

/// Gives this run a sign for each second in which `child` has moved bytes.
#[cfg(feature = "ffmpeg")]
fn watch(child: &Child) -> Watch {
    let Some(sign) = Sign::of_this_run() else { return Watch(None) };
    let ((over, ends), pid) = (mpsc::channel(), child.id());
    std::thread::spawn(move || {
        let moved = || meter(pid).map_or(0, |(_, bytes)| bytes);
        let mut before = moved();
        while ends.recv_timeout(SAMPLE_INTERVAL) == Err(RecvTimeoutError::Timeout) {
            let now = moved();
            if now > before {
                sign.give();
            }
            before = now;
        }
    });
    Watch(Some(over))
}

/// [`Command::output`], watched.
#[cfg(feature = "ffmpeg")]
pub fn output(cmd: &mut Command) -> io::Result<Output> {
    let (child, _watch) = start(cmd)?;
    child.wait_with_output()
}
