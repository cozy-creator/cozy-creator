//! Another program takes most of the computer's memory while a model holds much of it, with real processes. By hand, with the test
//! program that `cargo test --no-run` builds: `<program> memory::other_programs --ignored --test-threads 1`, on Linux in a delegated
//! cgroup in which nothing else runs (`sudo systemd-run --uid=$UID --pipe --wait -p Delegate=yes …`), a test at a time.
use super::*;
use platform::contain;
use platform::process::Birth;
use platform::shm::SharedSlab;
use std::io::{BufRead, BufReader, Read};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

const MIB: usize = 1 << 20;
/// A piece of shared memory, in MiB.
const SLAB: usize = 64;

/// A process that holds RAM: `more <MiB>` takes some of its own, `share <MiB>` some that Linux counts as shared, as what CUDA hands
/// out locked, and `less <MiB>` gives some back. It says what it holds after each.
#[test]
#[ignore = "started by the tests below"]
fn holder() {
    // As `Holder` starts it, not with the others.
    if !std::env::args().any(|arg| arg == "--exact") {
        return;
    }
    let (mut own, mut shared) = (Vec::<Vec<u8>>::new(), Vec::<SharedSlab>::new());
    println!("\nholds 0");
    for line in std::io::stdin().lines().map_while(Result::ok) {
        let (what, mib) = line.split_once(' ').unwrap();
        let mib: usize = mib.parse().unwrap();
        match what {
            "more" => own.resize_with(own.len() + mib, || vec![1; MIB]),
            "share" => shared.resize_with(shared.len() + mib.div_ceil(SLAB), || {
                let mut slab = SharedSlab::create("other-programs", SLAB * MIB).unwrap();
                slab.as_mut_slice().fill(1);
                slab
            }),
            _ => {
                let slabs = mib.div_ceil(SLAB).min(shared.len());
                shared.truncate(shared.len() - slabs);
                own.truncate(own.len().saturating_sub(mib.saturating_sub(slabs * SLAB)));
            }
        }
        println!("holds {}", own.len() + shared.len() * SLAB);
    }
}

struct Holder { child: Child, to: ChildStdin, from: BufReader<ChildStdout> }

impl Holder {
    fn start(mib: usize, home: impl FnOnce(u32)) -> Self {
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "memory::other_programs::holder", "--ignored", "--nocapture"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        home(child.id());
        let (to, from) = (child.stdin.take().unwrap(), BufReader::new(child.stdout.take().unwrap()));
        let mut holder = Self { child, to, from };
        assert_eq!(holder.said(), Some(0));
        assert_eq!(holder.tell("more", mib), Some(mib));
        holder
    }

    /// What it holds after that, in MiB. None: it is gone.
    fn tell(&mut self, what: &str, mib: usize) -> Option<usize> {
        writeln!(self.to, "{what} {mib}").ok()?;
        self.said()
    }

    fn said(&mut self) -> Option<usize> {
        self.from.by_ref().lines().map_while(Result::ok).find_map(|line| line.trim().strip_prefix("holds ")?.parse().ok())
    }
}

impl Drop for Holder {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// On Linux the model is in a contained machine, whose limit the kernel keeps, and the other program isn't.
struct Homes {
    #[cfg(target_os = "linux")]
    model: contain::Scope,
    #[cfg(target_os = "linux")]
    other: PathBuf,
}

#[cfg(target_os = "linux")]
impl Homes {
    fn new() -> Self {
        let namespace = contain::namespace(std::path::Path::new("other-programs"));
        let other = contain::contain(&namespace).expect("a delegated cgroup").parent().unwrap().join("others");
        fs::create_dir_all(&other).unwrap();
        let model = contain::Scope::create(&namespace).unwrap();
        assert!(model.cgroup_relative().is_some(), "no cgroup of its own");
        Self { model, other }
    }

    fn model(&self, pid: u32) {
        self.model.adopt(pid).unwrap();
    }

    fn other(&self, pid: u32) {
        fs::write(self.other.join("cgroup.procs"), pid.to_string()).unwrap();
    }

    fn killed(&self) -> bool {
        self.model.oom_killed()
    }
}

#[cfg(not(target_os = "linux"))]
impl Homes {
    fn new() -> Self {
        Self {}
    }

    fn model(&self, _: u32) {}

    fn other(&self, _: u32) {}

    fn killed(&self) -> bool {
        false
    }
}

/// How the model answers when other programs need RAM.
#[derive(Clone, Copy, PartialEq)]
enum Model {
    /// It runs nothing, and leaves.
    Idle,
    /// It runs, and gives back what it's asked for.
    Gives,
    /// It runs, and has only what makes it slow, as a mixture whose layers are streamed then.
    GetsSlow,
    /// It runs, and gives nothing, as one that is loading.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    Keeps,
}

/// The other program takes 256 MiB at a time, up to `share` of what the computer has available, or until the model is stopped. The
/// model holds `holds` of that. What it does with a look is what the pool does (`Pool::host_short`).
fn others_take(share: f64, holds: f64, how: Model) {
    let (homes, running) = (Homes::new(), how != Model::Idle);
    let available = || host_memory::available_outside() as usize / MIB;
    let whole = available();
    let holds = (whole as f64 * holds) as usize;
    // As Qwen4's process: little of its own. What Windows counts of CUDA's isn't known, so there it's all its own.
    let own = if cfg!(target_os = "linux") { 1024 } else { holds };
    let mut model = Holder::start(own, |pid| homes.model(pid));
    let all = model.tell("share", holds - own).unwrap();
    let mut other = Holder::start(0, |pid| homes.other(pid));

    let log = tempfile::tempdir().unwrap();
    let (calls, tenants, pid) = (Running::default(), Tenants::default(), model.child.id());
    let exact = Exact::open(&Birth::of(pid).unwrap()).unwrap().unwrap();
    tenants.lock().unwrap().insert(pid, Tenant { plan: "model".into(), start: 0, width: 1, exact });
    let _call = running.then(|| calls.start(RunKey::new(None, "chat"), Some(pid)));
    let host = Host::watch(HostMode::Shared, calls, tenants, &MemoryLog::at(log.path().to_owned())).expect("watch");
    let (model, stopped, goes_on) = (Arc::new(Mutex::new(model)), Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
    let (asked, short, stops, back) = (Arc::clone(&model), Arc::clone(&host), Arc::clone(&stopped), Arc::clone(&goes_on));
    let events = react(Arc::clone(&host), move || {
        if short.is_over() {
            back.store(true, Ordering::Release);
        }
        let Some(look) = short.found() else { return };
        let (missing, needed) = (look.room().unsigned_abs() as usize, look.needed() as usize);
        let mut model = asked.lock().unwrap();
        let gives = match how {
            Model::Idle if !look.is_worth_a_model() => return,
            Model::Idle | Model::Gives => missing,
            Model::GetsSlow => needed,
            Model::Keeps => 0,
        };
        if model.tell("less", gives.div_ceil(MIB)).is_some() && !running {
            return short.went();
        }
        if short.asked_in_vain() && look.has_come_to_the_last() && !stops.swap(true, Ordering::AcqRel) {
            println!("stopped with {} MiB left", look.outside >> 20);
            model.tell("less", all);
            short.stopped();
        }
    })
    .unwrap();
    // As the pool does it once a model is loaded.
    host.nudge();

    let (_, unused) = host_memory::swap();
    let swapped = || unused.saturating_sub(host_memory::swap().1) >> 20;
    let (mut took, mut least) = (0, whole);
    while (took as f64) < whole as f64 * share && !stopped.load(Ordering::Acquire) {
        took = other.tell("more", 256).expect("the other program lives");
        if running {
            host.nudge();
        }
        // A model that gives nothing is stopped a second after it was asked.
        std::thread::sleep(Duration::from_millis(if how == Model::Keeps { 200 } else { 100 }));
        least = least.min(available());
        let limit = contain::budget().map(|budget| budget.max >> 20);
        println!("others took {took} MiB, {} left, limit {limit:?}, swapped {}", available(), swapped());
        assert!(!homes.killed(), "the kernel ended the model's process after others took {took} MiB");
    }
    assert_eq!(stopped.load(Ordering::Acquire), how == Model::Keeps, "a model is stopped only if it gives nothing");
    if how == Model::Keeps {
        // Nobody looks but the watcher itself.
        for _ in 0..200 {
            if !goes_on.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(100));
            }
        }
        println!("{} MiB are left, less than the reserve", available());
        assert!(available() < 4096, "this shows nothing");
        assert!(goes_on.load(Ordering::Acquire), "stopped runs wait for RAM that a small computer never has free");
    }
    #[cfg(target_os = "linux")]
    {
        // Runs share the computer's RAM, not a share of what this machine is left.
        let (computer, own) = (host_memory::computer().unwrap(), host_memory::limit().unwrap());
        assert!(own < computer, "no limit of its own");
        assert_eq!(crate::scheduler::HostRamBudget::default_node_host_budget_bytes(), computer * 3 / 4);
    }
    drop(events);
    host.stop();
    let holds = model.lock().unwrap().tell("less", 0).expect("the model's process lives");
    println!("the model holds {holds} MiB of {all}, {} are left, {least} at least", available());
    assert!(holds < all, "nothing was asked for");
    assert!(swapped() < 64, "the computer swaps");
}

#[test]
#[ignore = "takes most of the computer's memory"]
fn a_running_model_gives_back_and_outlives_other_programs() {
    others_take(0.45, 0.4, Model::Gives);
}

/// All that may be page-locked is ([`varena::compute_lock_limit_bytes`]).
#[test]
#[ignore = "takes most of the computer's memory"]
fn a_model_that_holds_all_it_may_gives_back_and_outlives_other_programs() {
    others_take(0.6, 0.7, Model::GetsSlow);
}

#[test]
#[ignore = "takes most of the computer's memory"]
fn an_idle_model_gives_back_and_outlives_other_programs() {
    others_take(0.75, 0.4, Model::Idle);
}

#[test]
#[ignore = "takes most of the computer's memory"]
fn a_model_gets_slow_before_it_is_stopped() {
    others_take(0.75, 0.4, Model::GetsSlow);
}

/// On a computer with 16 GB of which other programs leave 3. Not on Windows, which pages out what isn't locked, so this model would
/// seem to give RAM back all the time.
#[cfg(target_os = "linux")]
#[test]
#[ignore = "takes most of the computer's memory"]
fn a_stopped_run_goes_on_without_the_whole_reserve() {
    others_take(0.95, 0.14, Model::Keeps);
}
