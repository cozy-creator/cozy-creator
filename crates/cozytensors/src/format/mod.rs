//! `cozytensors/1` and TensorFS documents: types, strict reads, and deterministic serialization.
//!
//! Pure zero-network, zero-async, zero-quantizer runtime format layer.

mod cbor;
mod contract;
pub mod decode;
mod doc;
mod dtype;
mod fit;
pub mod json;
mod model;
mod operation_fit;
mod role;
pub mod tables;
mod value;

pub use contract::{Blocks, Contract, Entry, CONTRACT_FORMAT};
pub use decode::{check, decode, PartBytes, SCHEMES};
pub use doc::{
    is_digest, segment, Body, ClassRef, Component, Encoding, GlobalScale, GroupDescriptor, Header,
    Location, Metadata, NibbleOrder, ObjectRef, Part, Pipeline, Provenance, ScaleLayout, Span,
    Tensor, CONFIG_FILE,
};
pub use dtype::Dtype;
pub use fit::{Fit, FitKind, FitResult, Problem, Reason, FIT_CAP, FIT_FORMAT};
pub use json::config_json;
pub use model::{
    check_file, label, model_name, newest_by, newest_first, Model, Release, ReleaseVisibility,
    Tree, CHUNKS_DIR, ROOT_ORG,
};
pub use operation_fit::{fit_operations, FitBinding, FitSource, OperationFit};
pub use tables::{
    tensor_key_matches_pattern, TableEntry, TableIndex, TABLE_INDEX_FORMAT, TABLE_INDEX_PATH,
};
pub use value::{Config, ConfigValue, Value};

/// Every packed part starts at a multiple of 4 KiB (`cozytensors/1` spec).
pub const ALIGN: u64 = 4096;

pub const HEADER_FORMAT: &str = "cozytensors/1";
pub const MODEL_FORMAT: &str = "cozytensors.model/1";
pub const LEGACY_MODEL_FORMAT: &str = "cozytensors.repo/1";
/// The path a writer gives a commit's header.
pub const HEADER_PATH: &str = "model.cozytensors";
/// A commit: `{format, lane, files: {path: object}}`.
pub const TREE_FORMAT: &str = "cozytensors.tree/1";

/// Whether a tree's file at `path` is a header (spec §3): a `.cozytensors` file, at any depth.
pub fn is_header(path: &str) -> bool {
    path.rsplit('/')
        .next()
        .is_some_and(|name| name.ends_with(".cozytensors"))
}

/// Why a document or tensor cannot be read, decoded or encoded.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// The bytes are not a valid document of the expected kind.
    #[error("invalid document: {0}")]
    Invalid(String),
    /// The `format` tag names another document kind or major version.
    #[error("format {found:?} is not {expected} (any minor): another kind of document, or a newer TensorFS wrote it (on a cozy machine, `cozy machine update <machine>`)")]
    Format {
        found: String,
        expected: &'static str,
    },
    /// The tensor reads, but this reader has no decoder for its scheme.
    #[error("unknown scheme {0:?}: its parts read raw, decode is refused: a newer TensorFS may decode it (on a cozy machine, `cozy machine update <machine>`)")]
    UnknownScheme(String),
    /// A known scheme whose params, parts or logical dtype break its definition.
    #[error("cannot decode: {0}")]
    Decode(String),
    /// Values or arrays a scheme's encoder cannot write.
    #[error("cannot encode: {0}")]
    Encode(String),
}

/// A result that fails with a format `Error`.
pub type Result<T> = std::result::Result<T, Error>;

/// Returns `Err(Error::Invalid)` with this detail.
pub fn invalid<T>(detail: impl Into<String>) -> Result<T> {
    Err(Error::Invalid(detail.into()))
}

/// `<name>/<major>` or `<name>/<major>.<minor>`: a reader takes any minor of its major.
pub fn check_format(found: &str, expected: &'static str) -> Result<()> {
    let ok = found.strip_prefix(expected).is_some_and(|rest| {
        rest.is_empty()
            || rest
                .strip_prefix('.')
                .is_some_and(|m| !m.is_empty() && m.bytes().all(|c| c.is_ascii_digit()))
    });
    if ok {
        Ok(())
    } else {
        Err(Error::Format {
            found: found.into(),
            expected,
        })
    }
}
