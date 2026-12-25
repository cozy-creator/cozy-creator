//! `cozytensors`: read-only, zero-network, zero-async runtime format, pure-Rust CPU reference
//! decoders (`format::decode`), canonical [`ExecLayout`] validator, and CAS checkpoint reader.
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
pub mod sha256;
pub mod store;

pub use exec_layout::{
    validate_ggml_row_tail_zeroed, ExecLayout, GgmlExpertStack, GgmlPlacement, GgmlQuant,
    GGML_MATRIX_ROW_PADDING,
};
pub use format::{
    is_valid_arch, Body, ClassRef, Component, ComponentV2, Config, ConfigValue, Dtype, Encoding,
    GlobalScale, GroupDescriptor, GroupKind, GroupMeta, Header, HeaderVersion, Location, Metadata,
    Model, NibbleOrder, ObjectRef, Part, PartBytes, Pipeline, Provenance, Release,
    ReleaseVisibility, ScaleLayout, Span, TableEntry, TableIndex, Tensor, Tree, Value,
    GROUP_ADAPTER_STAGE_BASE, GROUP_PINNED_SHARED, GROUP_STAGE_ONLY_BASE, HEADER_FORMAT_V2,
    SLAB_ALIGN,
};
pub use store::{
    Checkpoint, ObjectFetcher, ReadOnlyStore, Selection, ValidatedCheckpointMeta,
    ValidatedComponentMeta,
};
