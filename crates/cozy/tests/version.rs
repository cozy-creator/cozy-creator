//! The program and the Calcifer it becomes say the version it was built from: `main` hands it down before it picks a role.
#![cfg(unix)]

use std::process::{Command, Stdio};

fn cozy(home: &std::path::Path) -> Command {
    let mut cozy = Command::new(env!("CARGO_BIN_EXE_cozy"));
    cozy.env_clear().env("HOME", home).env("PATH", "/usr/bin:/bin").stdin(Stdio::null()).stderr(Stdio::null());
    cozy
}

#[test]
fn every_role_says_the_version_of_this_build() {
    let home = tempfile::tempdir().unwrap();
    let said = cozy(home.path()).arg("--version").output().unwrap();
    assert_eq!(String::from_utf8_lossy(&said.stdout).trim(), format!("cozy {}", build_stamp::VERSION));

    let own = home.path().join("cozy");
    let mut calcifer = cozy(home.path()).args(["calcifer", "--home"]).arg(&own).stdout(Stdio::null()).spawn().unwrap();
    // What finds a running Calcifer reads this record; it's written before the first answer.
    let record = loop {
        if let Ok(record) = std::fs::read(platform::paths::Home::at(&own).calcifer_lock().with_extension("lock.holder")) && record.ends_with(b"\n") {
            break record;
        }
        assert!(calcifer.try_wait().unwrap().is_none(), "Calcifer ended before it was up");
        std::thread::sleep(std::time::Duration::from_millis(50));
    };
    calcifer.kill().unwrap();
    calcifer.wait().unwrap();
    let record: serde_json::Value = serde_json::from_slice(&record).unwrap();
    assert_eq!(record["version"], build_stamp::VERSION, "{record}");
}
