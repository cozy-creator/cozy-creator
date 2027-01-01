//! What a process starts with `end_with_this_process` or `spawn_tied` ends once it has. With a `main` of its own: the test harness runs tests on other
//! threads, where that's refused.
#[cfg(target_os = "linux")]
fn main() {
    use platform::process::{Birth, Exact, become_subreaper, end_with_this_process, spawn_tied};
    use rustix::process::{Pid, Signal, WaitOptions, kill_process, waitpid};
    use std::{io::BufRead as _, process::Command, time::Duration};

    let served = || {
        let mut command = Command::new("sleep");
        command.arg("600");
        command
    };
    if std::env::args().nth(1).as_deref() == Some("supervisor") {
        let mut command = served();
        end_with_this_process(&mut command).unwrap();
        println!("{}", command.spawn().unwrap().id());
        loop {
            std::thread::park();
        }
    }
    if std::env::args().nth(1).as_deref() == Some("tied") {
        // Started by a thread that waits for it, and left by a process that's killed.
        std::thread::spawn(move || {
            let (mut child, _tie) = spawn_tied(&mut served()).unwrap();
            println!("{}", child.id());
            child.wait().unwrap();
        }).join().unwrap();
        return;
    }
    let refused = std::thread::spawn(move || end_with_this_process(&mut served())).join().unwrap();
    assert!(refused.is_err(), "another thread than the main one started it");

    // What the supervisor leaves behind becomes this process's child.
    become_subreaper().unwrap();
    for (how, signal) in [("supervisor", Signal::TERM), ("tied", Signal::KILL)] {
        let mut supervisor = Command::new(std::env::current_exe().unwrap()).arg(how).stdout(std::process::Stdio::piped()).spawn().unwrap();
        let mut line = String::new();
        std::io::BufReader::new(supervisor.stdout.take().unwrap()).read_line(&mut line).unwrap();
        let served: u32 = line.trim().parse().unwrap();
        let left = Exact::open(&Birth::of(served).unwrap()).unwrap().unwrap();
        assert!(!left.wait_for(Duration::from_millis(200)).unwrap(), "it ended before its supervisor");
        supervisor.kill().unwrap();
        supervisor.wait().unwrap();
        let ended = left.wait_for(Duration::from_secs(10)).unwrap();
        let served = Pid::from_raw(served as i32).unwrap();
        if !ended {
            kill_process(served, Signal::KILL).unwrap();
        }
        let (_, status) = waitpid(Some(served), WaitOptions::empty()).unwrap().unwrap();
        assert_eq!(status.terminating_signal(), Some(signal.as_raw()), "{how}");
    }
}
#[cfg(not(target_os = "linux"))]
fn main() {}
