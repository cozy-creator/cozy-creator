//! TensorFS: single-writer local CAS store (`StoreWriter`), durable worker leases & restart
//! reconciliation, disk budget, LRU GC, verification, and (with `net`, on by default) Hub/S3/R2
//! fetch, `hf_remote` HTTP helper, and the async `Client` session API (`tfs-315`, `tfs-316`).
//!
//! Offline ETL, model converters, families, quantizers (`faer`/`rayon`/`pulp`), repacking, export,
//! and the `tfs` CLI live in `tensorfs-tools`. Pure zero-network runtime reading lives in `cozytensors`.
#![deny(unreachable_pub)]

// Unsafe code is denied by default and allowed only at the explicit native boundary modules.
#![deny(unsafe_code, clippy::undocumented_unsafe_blocks)]

/// File descriptor headroom: how many a process may hold open, and what's left.
#[cfg(feature = "net")]
pub(crate) mod descriptors;
/// Derived weights (merged LoRAs) in the OS's temporary storage, under a cap (cl-1318).
pub mod derived;
pub use cozytensors::{direct, err, home, host_budget, sha256, ExecLayout, GgmlQuant};
pub mod failure;
pub use failure::{Failure, Kind, Result};
pub mod format;
pub use format::{
    tensor_key_matches_pattern, TableEntry, TableIndex, TABLE_INDEX_FORMAT, TABLE_INDEX_PATH,
};
/// A header's precision family, by the lane rule's table (spec §7).
pub mod precision;
pub mod store;
pub use store::Selection;
/// A checkpoint's objects held to their digests.
#[cfg(feature = "net")]
mod verification;
#[cfg(feature = "net")]
pub use verification::VerificationReport;

#[cfg(feature = "net")]
pub mod fetch;
/// Lightweight remote source parser, lister, and verified downloader (`hf://`, `hf://datasets/`,
/// `civitai://`, HTTPS, local) shared by `cli`, `engine`, and `tensorfs-tools` (`tfs-315`).
#[cfg(feature = "net")]
pub mod hf_remote;

/// The public session API; networking uses the caller's async runtime.
#[cfg(feature = "net")]
pub mod session;
#[cfg(feature = "net")]
pub use session::{
    bearer, Boxed, Checkpoint, CheckpointFile, Client, Component, Config, Download, Endpoint,
    Fetched, HeaderMap, LoadOutcome, LoadPlan, LoadPolicy, LoadProgress, LoadTicket, Open,
    Progress, Read, ReadInto, Ready, Ref, Request, TokenProvider,
};

/// The on-disk store this build reads and writes, shared by every process on a machine. A
/// change an older build would misread bumps it (`tensorfs.store/1`: trees and D10 headers).
pub const STORE_FORMAT: u32 = 1;

/// This TensorFS's version (PEP 440; build.rs).
pub const VERSION: &str = env!("TENSORFS_VERSION");
