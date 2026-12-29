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
pub mod volume_key;
#[cfg(feature = "tools")]
pub mod tools;
pub mod tree;
#[cfg(feature = "update")]
pub mod update;
pub mod yaml;

pub use cozy_plugin_spec::{
    AcceleratorBackend, ConcurrencyMode, EntrypointCapabilities,
};

/// The commit this build is from (`build.rs`).
pub const COMMIT: &str = env!("COZY_COMMIT");
/// This cozy's version (`build.rs`): a release (`0.25.0`), the open RC's dev version with its commit
/// (`0.29.0-dev+g1a2b3c4d`), or a monotonic SemVer RC prerelease (`0.29.0-rc.18+g1a2b3c4d`).
pub const VERSION: &str = env!("COZY_VERSION");
/// The release this cozy is, or a dev build was built from ([`VERSION`] without its commit: `0.25.0`, `0.29.0-dev`, `0.29.0-rc.18`):
/// what a release can fetch, and the release of every built-in package.
pub const RELEASE: &str = env!("COZY_RELEASE");

#[cfg(test)]
mod commit_tests {
    #[test]
    fn embedded_commit_is_recorded_for_git_checkout_or_stamped_source() {
        let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir.parent().and_then(std::path::Path::parent);
        let has_source_commit =
            root.is_some_and(|r| r.join(".git").exists() || r.join("COZY_COMMIT").is_file());
        if has_source_commit {
            assert_ne!(
                crate::COMMIT,
                "unknown",
                "builds from a git checkout or stamped source tree must record the real commit SHA"
            );
            assert!(
                crate::COMMIT.len() >= 8 && crate::COMMIT.bytes().all(|b| b.is_ascii_hexdigit()),
                "expected hex commit SHA, got {:?}",
                crate::COMMIT
            );
            if env!("CARGO_PKG_VERSION").ends_with("-dev") {
                let short = &crate::COMMIT[..8];
                assert!(
                    crate::VERSION.ends_with(&format!("+g{short}")),
                    "dev version {:?} should include +g{short}",
                    crate::VERSION
                );
            }
        }
    }
}
