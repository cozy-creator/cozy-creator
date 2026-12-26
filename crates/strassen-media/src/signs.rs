//! Signs that an FFmpeg which a run waits for gets on, for whoever would otherwise take a slow one for a hang: each frame that it takes, and
//! each second in which it moves bytes. One that is only busy is told apart from that: on a computer whose memory is full the kernel can work
//! for minutes on its behalf before it takes a frame. One that waits says neither.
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
use platform::{liveness::SAMPLE_INTERVAL, process::used};

/// What an FFmpeg may use a second and still count as waiting, 5 % of a core: from 7 on it wakes up by itself now and then, and Linux counts in
/// steps of 10 ms. One that works uses a whole core or more.
#[cfg(feature = "ffmpeg")]
const DOZING_CPU_NS: u64 = 50_000_000;

/// How often the FFmpegs of a run got on, and how often one was only busy.
#[derive(Debug, Default)]
pub struct Heard {
    pub got_on: AtomicU64,
    pub busy: AtomicU64,
}

thread_local! {
    static COUNTED_IN: RefCell<Option<Arc<Heard>>> = const { RefCell::new(None) };
}

/// Counts in `heard` what every FFmpeg does that `run` starts on this thread.
pub fn counted_in<T>(heard: &Arc<Heard>, run: impl FnOnce() -> T) -> T {
    struct Before(Option<Arc<Heard>>);
    impl Drop for Before {
        fn drop(&mut self) {
            COUNTED_IN.set(self.0.take());
        }
    }
    let _before = Before(COUNTED_IN.replace(Some(Arc::clone(heard))));
    run()
}

/// Gives the signs of the run on whose thread it was made, on any thread.
#[derive(Clone, Debug)]
pub struct Sign(Arc<Heard>);

impl Sign {
    /// `None` outside of a run, where nobody would hear them.
    pub fn of_this_run() -> Option<Self> {
        COUNTED_IN.with_borrow(Clone::clone).map(Self)
    }

    pub fn give(&self) {
        self.0.got_on.fetch_add(1, Ordering::Release);
    }

    pub fn busy(&self) {
        self.0.busy.fetch_add(1, Ordering::Release);
    }
}

/// Watches a process until it is dropped.
#[cfg(feature = "ffmpeg")]
#[must_use]
pub struct Watch(#[expect(dead_code, reason = "dropped, it ends the watching thread")] Option<Sender<()>>);

/// Tells this run for each second whether `child` has moved bytes or, if not, was busy. The time it waited for a CPU isn't work: on a busy
/// computer one that only wakes up has 0.2 s of that at times.
#[cfg(feature = "ffmpeg")]
pub fn watch(child: &Child) -> Watch {
    let Some(sign) = Sign::of_this_run() else { return Watch(None) };
    let ((over, ends), pid) = (mpsc::channel(), child.id());
    std::thread::spawn(move || {
        let mut before = used(pid).unwrap_or_default();
        while ends.recv_timeout(SAMPLE_INTERVAL) == Err(RecvTimeoutError::Timeout) {
            let now = used(pid).unwrap_or(before);
            if now.1 > before.1 {
                sign.give();
            } else if now.0.saturating_sub(before.0) > DOZING_CPU_NS {
                sign.busy();
            }
            before = now;
        }
    });
    Watch(Some(over))
}

/// [`Command::output`], watched.
#[cfg(feature = "ffmpeg")]
pub fn output(cmd: &mut Command) -> io::Result<Output> {
    let child = cmd.spawn()?;
    let _watch = watch(&child);
    child.wait_with_output()
}
