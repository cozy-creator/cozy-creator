//! What `main` does before it picks a role.
#![cfg(target_os = "linux")]

use std::io::Read;
use std::process::{Command, Stdio};

/// 1 is the one value at which Linux writes no core and starts no crash handler. What a process starts inherits it.
#[test]
fn every_cozy_process_limits_its_cores() {
    for role in [&["--version"][..], &["calcifer", "--help"], &["machine", "serve", "--help"]] {
        let mut cozy = Command::new(env!("CARGO_BIN_EXE_cozy"));
        let mut child = cozy.args(role).stdin(Stdio::null()).stdout(Stdio::piped()).spawn().unwrap();
        // Once it has said something `main` has begun, and one that has ended keeps its limits until it's waited for.
        child.stdout.take().unwrap().read_exact(&mut [0]).unwrap();
        let limits = std::fs::read_to_string(format!("/proc/{}/limits", child.id())).unwrap();
        child.wait().unwrap();
        let cores = limits.lines().find_map(|line| line.strip_prefix("Max core file size")).unwrap();
        assert_eq!(cores.split_whitespace().take(2).collect::<Vec<_>>(), ["1", "1"], "{role:?}");
    }
}

/// Windows gives a program's first thread 1 MB, less than a command needs in a debug build (cl-1709).
#[test]
fn a_command_does_not_run_on_the_first_threads_stack() {
    let mut cozy = Command::new("sh");
    let said = cozy.args(["-c", "ulimit -s 1024 && exec \"$0\" schema", env!("CARGO_BIN_EXE_cozy")]).stdin(Stdio::null()).output().unwrap();
    assert!(said.status.success(), "{}: {}", said.status, String::from_utf8_lossy(&said.stderr));
}
