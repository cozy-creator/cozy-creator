//! Signs that an FFmpeg which a run waits for goes on working, for whoever would otherwise take a slow one for a hang.
//!
//! Its work is the only thing that shows it: on a computer whose memory is full the kernel can be busy for minutes on its behalf before it
//! has taken a single frame. One that waits, for a frame or for ever, gives no sign.
use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(feature = "ffmpeg")]
use std::{
    io,
    process::{Child, Command, Output},
    sync::mpsc::{self, RecvTimeoutError, Sender},
    time::Instant,
};

#[cfg(feature = "ffmpeg")]
use platform::{
    liveness::{ProcessSampler, SAMPLE_INTERVAL, State, Tracker},
    process::Birth,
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

/// What an FFmpeg may use a second and still count as waiting, 5 % of a core. From 7 on it wakes up by itself now and then, and Linux counts
/// in steps of 10 ms, so with less than that a waiting one would seem to work every minute or so. One that works uses a whole core or more,
/// or moves bytes. The time it waits for a CPU doesn't count: on a busy computer one that only wakes up has 0.2 s of that at times.
#[cfg(feature = "ffmpeg")]
const DOZING_CPU_NS_PER_SEC: u64 = 50_000_000;

/// Watches a process until it is dropped.
#[cfg(feature = "ffmpeg")]
#[must_use]
pub struct Watch(#[expect(dead_code, reason = "dropped, it ends the watching thread")] Option<Sender<()>>);

/// Gives this run a sign whenever `child`, or what it has started, has worked since the last look: used the processor or moved bytes.
#[cfg(feature = "ffmpeg")]
pub fn watch(child: &Child) -> Watch {
    let Some((sign, birth)) = Sign::of_this_run().zip(Birth::of(child.id()).ok()) else { return Watch(None) };
    let (over, ends) = mpsc::channel();
    std::thread::spawn(move || {
        let mut sampler = ProcessSampler::new(birth).used_only();
        let mut tracker = Tracker::new(Instant::now()).with_idle_cpu_ns_per_sec(DOZING_CPU_NS_PER_SEC);
        let mut look = || tracker.observe(&sampler.sample(0), Instant::now()).state;
        look();
        while ends.recv_timeout(SAMPLE_INTERVAL) == Err(RecvTimeoutError::Timeout) {
            if look() == State::Working {
                sign.give();
            }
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
