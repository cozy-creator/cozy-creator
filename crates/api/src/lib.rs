//! The types of every cozy API, and nothing that speaks one. `calcifer` is Calcifer's HTTP API, which the CLI and
//! the page call; `machine` is a machine's (Engine's), which Calcifer calls; the rest are the pieces and formats
//! they share. No HTTP, TLS or async runtime: each client brings its own. The exceptions are the `hub` feature, the Hub's
//! client, which Calcifer and Engine both speak through, `tools`, on-demand tool fetching, and `update`, cozy's own update,
//! which the CLI and Calcifer share.
#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

pub mod builtins;
pub mod calcifer;
pub mod canonical_prompt;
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
pub mod invocation_plan;
pub mod machine;
pub mod model_ref;
pub mod names;
pub mod node_status;
pub mod output_capacity;
pub mod package_manifest;
pub mod param_inference;
pub mod prerelease;
pub mod registry;
pub mod release;
pub mod room;
pub mod sidecars;
pub mod stage;
pub mod target;
pub mod think;
pub mod tls;
#[cfg(feature = "tools")]
pub mod tools;
pub mod tree;
#[cfg(feature = "update")]
pub mod update;
pub mod workflow;
pub mod yaml;

pub use cozy_plugin_spec::{
    AcceleratorBackend, ConcurrencyMode, EntrypointCapabilities,
};

static BUILD: std::sync::OnceLock<(&str, &str)> = std::sync::OnceLock::new();

/// Said once by a program as it starts (`build_stamp::hand_down`). This crate doesn't know it itself: every crate above it would be compiled
/// anew for each commit.
pub fn built_as(commit: &'static str, version: &'static str) {
    let _ = BUILD.set((commit, version));
}
/// The commit this build is from; `unknown` in a crate's own tests.
pub fn commit() -> &'static str {
    BUILD.get().map_or("unknown", |build| build.0)
}
/// This cozy's version: a release (`0.25.0`), the open RC's dev version with its commit (`0.29.0-dev+g1a2b3c4d`), or a monotonic SemVer RC
/// prerelease (`0.29.0-rc.18+g1a2b3c4d`). A crate's own tests have it without a commit.
pub fn version() -> &'static str {
    BUILD.get().map_or(env!("CARGO_PKG_VERSION"), |build| build.1)
}
/// The release this cozy is, or a dev build was built from ([`version`] without its commit: `0.25.0`, `0.29.0-dev`, `0.29.0-rc.18`):
/// what a release can fetch, and the release of every built-in package.
pub fn release() -> &'static str {
    version().split_once('+').map_or(version(), |(release, _)| release)
}
