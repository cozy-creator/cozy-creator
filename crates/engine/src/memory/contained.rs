//! What the kernel does to a contained machine while other programs take the computer's memory. It needs a delegated cgroup in which
//! nothing else runs, so it's started by hand, with the test program built by `cargo test --no-run`:
//! `sudo systemd-run --uid=$UID --pipe --wait -p Delegate=yes <program> memory::contained --ignored --test-threads 1`
use super::*;
use platform::contain::{self, Scope};
use std::io::{BufRead, BufReader, Read};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

const MIB: usize = 1 << 20;
const ROLE: &str = "COZY_TEST_HOLDS_MIB";

/// A process that holds RAM: `more <MiB>` takes some, `less <MiB>` gives some back. It says what it holds after each.
#[test]
#[ignore = "started by the tests below"]
fn holder() {
    let Ok(first) = std::env::var(ROLE) else { return };
    let mut held: Vec<Vec<u8>> = vec![];
    let mut to = |mib: usize| {
        held.resize_with(mib, || vec![1; MIB]);
        println!("\nholds {mib}");
        mib
    };
    let mut now = to(first.parse().unwrap());
    for line in std::io::stdin().lines().map_while(Result::ok) {
        let (what, mib) = line.split_once(' ').unwrap();
        let mib: usize = mib.parse().unwrap();
        now = to(if what == "more" { now + mib } else { now.saturating_sub(mib) });
    }
}

struct Holder { child: Child, to: ChildStdin, from: BufReader<ChildStdout> }

impl Holder {
    fn start(mib: usize, home: impl FnOnce(u32)) -> Self {
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "memory::contained::holder", "--ignored", "--nocapture"])
            .env(ROLE, "0")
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
        self.from.by_ref().lines().map_while(Result::ok).find_map(|line| line.strip_prefix("holds ")?.parse().ok())
    }
}

impl Drop for Holder {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Another program takes 256 MiB at a time, up to `share` of what the computer has available, beside a model that holds two fifths of it
/// and gives back what it's asked for. `running`: the model's frames wake the watcher; an idle one has only the kernel's own events.
fn others_take(share: f64, running: bool) {
    let namespace = contain::namespace(std::path::Path::new("contained"));
    let root = contain::contain(&namespace).expect("a delegated cgroup");
    let others = root.parent().unwrap().join("others");
    fs::create_dir_all(&others).unwrap();
    let scope = Scope::create(&namespace).unwrap();
    assert!(scope.cgroup_relative().is_some(), "no cgroup of its own");

    let available = || host_memory::available_outside() as usize / MIB;
    let whole = available();
    let model = Holder::start(whole * 2 / 5, |pid| scope.adopt(pid).unwrap());
    let mut other = Holder::start(0, |pid| fs::write(others.join("cgroup.procs"), pid.to_string()).unwrap());

    let log = tempfile::tempdir().unwrap();
    let calls = Running::default();
    let _call = running.then(|| calls.start(RunKey::new(None, "chat"), Some(model.child.id())));
    let host = Host::watch(HostMode::Shared, calls, &MemoryLog::at(log.path().to_owned())).expect("watch");
    let model = Arc::new(Mutex::new(model));
    let (asked, short) = (Arc::clone(&model), Arc::clone(&host));
    let events = react(Arc::clone(&host), move || {
        let Some(look) = short.found() else { return };
        let missing = (look.room().unsigned_abs() as usize).div_ceil(MIB);
        if asked.lock().unwrap().tell("less", missing).is_some() {
            short.went();
        }
    })
    .unwrap();

    let (_, unused) = host_memory::swap();
    let mut took = 0;
    while (took as f64) < whole as f64 * share {
        took = other.tell("more", 256).expect("the other program lives");
        if running {
            host.nudge();
        }
        std::thread::sleep(Duration::from_millis(100));
        let limit = contain::budget().map(|budget| budget.max >> 20);
        println!("others took {took} MiB, {} left, limit {limit:?}, swapped {}", available(), (unused - host_memory::swap().1) >> 20);
        assert!(!scope.oom_killed(), "the kernel ended the model's process after others took {took} MiB");
    }
    drop(events);
    host.stop();
    let holds = model.lock().unwrap().tell("less", 0).expect("the model's process lives");
    println!("the model holds {holds} MiB of {}, {} are left", whole * 2 / 5, available());
    assert!(holds < whole * 2 / 5, "nothing was asked for");
}

#[test]
#[ignore = "needs a cgroup of its own"]
fn a_running_model_gives_back_and_outlives_other_programs() {
    others_take(0.45, true);
}

#[test]
#[ignore = "needs a cgroup of its own"]
fn an_idle_model_gives_back_and_outlives_other_programs() {
    others_take(0.75, false);
}
