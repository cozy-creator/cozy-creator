#![deny(unreachable_pub)]
// The machine API's error envelope is Engine's error type; refusals are cold paths, so its size
// costs nothing worth boxing it for.
#![allow(clippy::result_large_err)]
// Every OS call goes through platform or a safe wrapper (xs-067).
#![forbid(unsafe_code)]
mod access;
mod activity;
mod ahead;
mod adapter;
mod api;
pub mod arbiter_client;
mod blob_store;
mod boundary_json;
pub(crate) mod estimate;
mod call_memo;
mod catalog;
pub mod config;
mod child_launcher;
mod device_executor;
mod disk;
mod ephemeral;
mod execution;
mod gpu_service;
mod held_models;
mod gateway;
mod hub;
pub mod in_process;
mod calls;
pub use calls::GpuGrantCounters;
mod clients;
mod journal;
mod plans;
mod private_journal;
mod project_objects;
mod launch_identity;
mod machine;
pub use machine::local_sidecars::{CardPart, ForTheCard, card_is_ready, provision_local as provision_local_sidecars};
mod memo;
mod memory;
mod native_executor;
pub use native_executor::enable_multi_call_runtime;
mod objects;
mod one_per;
mod origin;
mod others;
use tensorfs::precision;
mod process;
pub(crate) mod private_io;
mod products;
mod seam;
pub(crate) mod sealed_vault;
mod published;
mod reclaim;
mod registry;
mod run_table;
mod runs;
pub use runs::request_refused;
pub mod serve;
pub use strassen_media;
pub mod scheduler;
mod slowed;
mod service;
mod stage;
mod stage_times;
mod stop;
mod stored;
mod storage;
mod triage;
mod trees;
mod uuid;
mod vault_store;
mod wasm_exec;

/// Writes a program that is started right away, by a process of its own: a process another test starts meanwhile would hold a copy
/// of our open file, and Linux starts nothing that is open for writing.
#[cfg(all(test, unix))]
fn program(path: &std::path::Path, text: &str) {
    use std::io::Write as _;
    let mut writer = std::process::Command::new("/bin/sh")
        .args(["-c", r#"cat > "$0" && chmod 755 "$0""#])
        .arg(path)
        .stdin(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    writer.stdin.take().unwrap().write_all(text.as_bytes()).unwrap();
    assert!(writer.wait().unwrap().success());
}
