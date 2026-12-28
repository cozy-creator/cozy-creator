//! A daemon starts itself anew with a cleaned environment once at most (cl-1849): macOS puts a variable of its own into every process, and
//! Calcifer started itself for it without end.
#![cfg(unix)]

/// `cozy calcifer --once` with `set` in its environment, as the process whose number its mark has (`$$`: `exec` keeps it), or with `mark`.
fn once(mark: &str, set: &[(&str, &str)]) -> (bool, String) {
    let home = tempfile::tempdir().unwrap();
    let mut cozy = std::process::Command::new("/bin/sh");
    cozy.args(["-c", &format!("exec \"$0\" \"$@\" {mark}"), env!("CARGO_BIN_EXE_cozy"), "calcifer", "--once", "--home"]).arg(home.path().join("cozy"));
    cozy.env_clear().env("HOME", home.path()).env("PATH", "/usr/bin:/bin").envs(set.iter().copied());
    let out = cozy.output().unwrap();
    (out.status.success(), String::from_utf8_lossy(&out.stderr).into_owned())
}

const SET: &[(&str, &str)] = &[("SET_BY_SOMEBODY", "1")];

/// Else each start on it would be made twice: the name goes on the allowlist (`UNIX_DAEMON_ALLOWLIST`).
#[test]
fn what_this_system_sets_itself_is_on_the_allowlist() {
    let (up, said) = once("", SET);
    assert!(up && !said.contains("the system itself sets"), "{said}");
}

#[test]
fn what_is_there_after_the_new_start_is_named_and_calcifer_goes_on() {
    let (up, said) = once("--environment-cleaned=$$", SET);
    assert!(up && said.contains("the system itself sets ") && said.contains("SET_BY_SOMEBODY"), "{said}");
}

#[test]
fn a_mark_from_outside_saves_no_variable_of_a_shell() {
    let (up, said) = once("--environment-cleaned=1", SET);
    assert!(up && !said.contains("SET_BY_SOMEBODY"), "{said}");
}
