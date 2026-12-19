//! `cozytensors`: read-only, zero-network, zero-async runtime format, pure-Rust CPU reference
//! decoders (`format::decode`), canonical [`ExecLayout`] validator, CAS checkpoint reader, and
//! [`DirectReader`] (`tfs-315`).
//!
//! Intentionally contains ZERO HTTP (`reqwest`/`rustls`), ZERO async (`tokio`), ZERO quantizers
//! (`faer`/`rayon`/`pulp`), and ZERO unsafe code (`#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

pub mod direct;
pub mod err;
pub mod exec_layout;
pub mod format;
pub mod home;
pub mod host_budget;
pub mod sha256;
pub mod store;

pub use direct::{
    DeviceTransferSink, DirectPlan, DirectReadStats, DirectReader, DirectReaderConfig, DirectSpan,
    HostSliceSink, InlinePatch, StagingSlot, ALIGN_4K, MAX_INLINE_PATCH_BYTES,
    MAX_TRANSFER_WINDOW_BYTES,
};
pub use exec_layout::{
    validate_ggml_row_tail_zeroed, ExecLayout, GgmlExpertStack, GgmlPlacement, GgmlQuant,
    GGML_MATRIX_ROW_PADDING,
};
pub use format::{
    Body, ClassRef, Component, Config, ConfigValue, Dtype, Encoding, GlobalScale, GroupDescriptor,
    Header, Location, Metadata, Model, NibbleOrder, ObjectRef, Part, PartBytes, Pipeline,
    Provenance, Release, ReleaseVisibility, ScaleLayout, Span, TableEntry, TableIndex, Tensor,
    Tree, Value,
};
pub use host_budget::{
    HostBudgetDenied, HostBudgetSnapshot, HostCreditBreakdown, HostCreditKind, HostCreditLease,
    HostMemoryBudget, HostMemoryLimits,
};
pub use store::{Checkpoint, ReadOnlyStore, Selection};
