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
pub use calls::{DEFAULT_MAX_IN_FLIGHT_CHILDREN, EngineChildDispatcher};
mod clients;
mod journal;
mod private_journal;
mod project_objects;
mod launch_identity;
mod line;
mod machine;
pub use machine::local_sidecars::provision_local as provision_local_sidecars;
mod memo;
mod memory;
mod native_executor;
pub use native_executor::enable_multi_call_runtime;
mod objects;
mod origin;
mod others;
mod output_capacity;
use tensorfs::precision;
mod process;
pub(crate) mod private_io;
mod products;
mod seam;
pub(crate) mod sealed_vault;
mod published;
mod reclaim;
mod runs;
pub mod serve;
pub use strassen_media;
pub mod scheduler;
mod slowed;
mod service;
mod stage;
mod stop;
mod stored;
mod storage;
mod triage;
mod trees;
mod uuid;
mod vault_store;
mod workflows;
