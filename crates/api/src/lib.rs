//! The types of every cozy API, and nothing that speaks one. `calcifer` is Calcifer's HTTP API, which the CLI and
//! the page call; `machine` is a machine's (Engine's), which Calcifer calls; the rest are the pieces and formats
//! they share. No HTTP, TLS or async runtime: each client brings its own. The exceptions are the `hub` feature, the Hub's
//! client, which Calcifer and Engine both speak through, `tools`, on-demand tool fetching, and `update`, cozy's own update,
//! which the CLI and Calcifer share.
#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

pub mod builtins;
pub mod calcifer;
pub mod choices;
pub mod code;
pub mod config;
pub mod contract;
pub mod custom_kernels;
pub mod digests;
pub mod env;
pub mod error;
pub mod estimate;
pub mod guides;
#[cfg(feature = "hub")]
pub mod hub;
pub mod interface;
pub mod ids;
pub mod machine;
pub mod model_ref;
pub mod names;
pub mod node_status;
pub mod package_manifest;
pub mod prerelease;
pub mod prompt_compiler;
pub mod registry;
pub mod release;
pub mod sidecars;
pub mod stage;
pub mod target;
pub mod tls;
#[cfg(feature = "tools")]
pub mod tools;
pub mod tree;
#[cfg(feature = "update")]
pub mod update;
pub mod workflow;
pub mod yaml;

/// The commit this build is from (`build.rs`).
pub const COMMIT: &str = env!("COZY_COMMIT");
/// This cozy's version (`build.rs`): a release (`0.25.0`), the open RC's dev version with its commit
/// (`0.29.0-dev+g1a2b3c4d`), or a monotonic SemVer RC prerelease (`0.29.0-rc.18+g1a2b3c4d`).
pub const VERSION: &str = env!("COZY_VERSION");
