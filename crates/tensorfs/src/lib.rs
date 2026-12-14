//! TensorFS: the cozytensors format, its store, writer and read engine; with `net` (on by default), fetch, import,
//! model families and the Client API. Without `net` it has no network or async runtime.
#![deny(unreachable_pub)]

// Unsafe code is denied by default and allowed only at the explicit native boundary modules.
#![deny(unsafe_code, clippy::undocumented_unsafe_blocks)]

/// File descriptor headroom: how many a process may hold open, and what's left.
pub(crate) mod descriptors;
/// Derived weights (merged LoRAs) in the OS's temporary storage, under a cap (cl-1318).
pub mod derived;
pub mod err;
pub mod failure;
pub use failure::{Failure, Kind, Result};
pub mod format;
/// Bidirectional GGUF ↔ HuggingFace tensor-name maps (`import/gguf_names.json`).
pub mod gguf_names;
pub mod home;
/// The read engine: byte ranges of files into host destinations, with a pluggable
/// [`io::FillDestination`] hook for device backends such as `tensorfs-cuda` (xs-055).
pub mod io;
/// Atomic GC lease table pinning active checkpoints, components, and objects against eviction.
pub mod lease;
pub use lease::{LeaseId, LeaseScope, LeaseSnapshot, LeaseTable, StoreLease};
/// A header's precision family, by the lane rule's table (spec §7).
pub mod precision;
/// Pure-CPU lossless checkpoint repacking into block-scoped 64 MiB aligned slabs.
pub mod repack;
/// Single-authority local TensorFS service (residency inspection, single-flight fetches, leases).
pub mod service;
pub use service::{
    FetchRequest, OfflineBackend, ProgressEvent, ProgressPhase, ProgressSubscription,
    ResidencyReport, Service, ServiceBackend, ServiceFetcher, SubscriptionId,
};
pub mod sha256;
pub mod store;
pub mod writer;
/// A checkpoint's objects held to their digests.
#[cfg(feature = "net")]
mod verification;
#[cfg(feature = "net")]
pub use verification::VerificationReport;

#[cfg(feature = "net")]
pub mod export;
/// Model families: each first-party model's canonical form, verified at ingest.
#[cfg(feature = "net")]
pub mod family;
#[cfg(feature = "net")]
pub mod fetch;
#[cfg(feature = "net")]
pub mod import;
/// Advanced engine and synchronous-language integration.
#[cfg(feature = "net")]
pub mod raw;

/// The public session API; networking uses the caller's async runtime.
#[cfg(feature = "net")]
mod session;
#[cfg(feature = "net")]
pub use session::{
    bearer, Boxed, Checkpoint, CheckpointFile, Client, Component, ComponentWriter, Config, Convert,
    ConversionControl, ConvertProgress, Download, Endpoint, Fetched, Format, HeaderMap, Open, Progress,
    LoadPlan, LoadTicket, LoadOutcome, LoadPolicy, LoadProgress, Ready,
    Read, ReadInto, Ref, Request, Selection, TokenProvider, Writer, WriterOptions,
};
#[cfg(all(feature = "net", feature = "quantize"))]
pub use session::{
    FitDetails, Normalization, NormalizationResult, NormalizeBf16Tensor, Quantization, QuantizationResult,
    QuantizedTensor, QuantizeFit, QuantizeTensor, quantization_implementation,
};

/// A writer of `store` that re-verifies each family claim before it commits (every writer tensorfs makes).
#[cfg(feature = "net")]
pub(crate) fn writer(store: &store::Store, base: Option<&store::Checkpoint>, key: Option<&str>) -> store::Result<writer::Writer> {
    let mut writer = store.writer(base, key)?;
    writer.before_commit(family::reverify);
    Ok(writer)
}

/// The on-disk store this build reads and writes, shared by every process on a machine. A
/// change an older build would misread bumps it (`tensorfs.store/3`: trees and D10 headers).
pub const STORE_FORMAT: u32 = 3;

/// This TensorFS's version, as its Python distribution says it (PEP 440; build.rs): a release (`0.26.0`), a build of the open RC's
/// dev line (`0.27.0.dev3298+g1a2b3c4d`), or a build of a release's commit (`0.26.0+dev.g1a2b3c4d`).
pub const VERSION: &str = env!("TENSORFS_VERSION");
