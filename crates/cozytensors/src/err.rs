//! Typed refusals. A refusal names its code and the first disagreeing thing with both sides.

use std::fmt;

macro_rules! codes {
    ($($v:ident),* $(,)?) => {
        /// What a refusal disagrees about; `as_str` gives its stable name.
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        #[allow(non_camel_case_types)]
        pub enum Code { $($v),* }
        impl Code {
            pub fn as_str(self) -> &'static str {
                match self { $(Code::$v => stringify!($v)),* }
            }
        }
    };
}

codes![
    // canonical-byte layer
    NONCANONICAL_ENCODING,
    DUPLICATE_KEY,
    UNKNOWN_FIELD,
    MISSING_FIELD,
    WRONG_TYPE,
    NON_INTEGER_NUMBER,
    NUMBER_RANGE,
    NON_ASCII_FIELD,
    MALFORMED_JSON,
    MALFORMED_CBOR,
    TRAILING_BYTES,
    DEPTH_CAP,
    SIZE_CAP,
    COUNT_CAP,
    KEY_GRAMMAR,
    // identity layer
    MALFORMED_DIGEST,
    UNKNOWN_FORMAT,
    OBJECT_ID_MISMATCH,
    LENGTH_MISMATCH,
    // arithmetic / geometry
    ARITH_OVERFLOW,
    DIVISION_REMAINDER,
    ZERO_ELEMENT,
    RANK_CAP,
    SHAPE_MISMATCH,
    DTYPE_MISMATCH,
    DTYPE_UNKNOWN,
    BYTE_LENGTH_MISMATCH,
    // header
    EMPTY_COMPONENTS,
    MISSING_TENSOR,
    ROLE_SET_MISMATCH,
    UNCITED_ENCODING,
    UNKNOWN_ENCODING,
    ENCODING_MISMATCH,
    INLINE_EXCLUSIVE,
    INLINE_THRESHOLD,
    BAD_BASE64,
    SORT_ORDER,
    TOTAL_REFS_CAP,
    TOTAL_BYTES_CAP,
    UNKNOWN_TO_LOCAL_CAPABILITY,
    // encoding spec
    OPTIONAL_ROLE_FORBIDDEN,
    UNKNOWN_RELATION,
    VECTORS_REQUIRED,
    // manifest
    PATH_ILLEGAL,
    PATH_ORDER,
    PATH_CASE_COLLISION,
    PATH_RESERVED,
    PATH_DIGEST_MISMATCH,
    ATTACHMENT_CARDINALITY,
    WHOLE_DIGEST_MISMATCH,
    NOT_CONTAINED,
    // registry / qualification
    CAPABILITY_UNQUALIFIED,
    VECTOR_MISMATCH,
    // object store
    STORE_ERA,
    STORE_ROOT_ABSENT,
    // There is no room: either the Store's recorded disk budget would be exceeded by an
    // admission that has not started yet, or the filesystem itself answered ENOSPC. It is a
    // VERDICT, never weather: a caller that retries it fails at the same byte forever, which
    // is exactly what the generic IO_FAILED an out-of-space write used to raise bought on
    // rented hardware (tfs-064).
    CAPACITY_EXHAUSTED,
    OBJECT_ABSENT,
    OBJECT_CORRUPT,
    RANGE_BOUNDS,
    NOT_REGULAR_FILE,
    PERMISSION_DENIED,
    IO_FAILED,
    // The disk itself refused to write or to read. Nothing else is an advice to look at the disk.
    DISK_FAILED,
    // ingest
    PICKLE_REFUSED,
    UNREGISTERED_ENCODING,
    // a run's model, some of it in an encoding no kernel computes with
    ENCODING_CANT_RUN,
    // a run's model, some of it of an architecture its package doesn't load
    ARCH_CANT_RUN,
    EVIDENCE_ARM_AMBIGUOUS,
    CROSS_SUBJECT_REPLAY,
    // ingest border (tfs-003): carrier
    ARCHIVE_REFUSED,
    GGUF_REFUSED,
    CARRIER_HEADER_CAP,
    CARRIER_GEOMETRY,
    CARRIER_TRUNCATED,
    CARRIER_OVERLAP,
    // ingest border: classification and authorization
    UNREGISTERED_FINGERPRINT,
    AMBIGUOUS_CLASSIFICATION,
    TENSOR_SCHEMA_MISMATCH,
    // ingest border: a converted source is no form of its family (keys and shapes), or its
    // permuted rows are not where the family's reference holds them (the layout probe)
    FAMILY_MISMATCH,
    LAYOUT_MISMATCH,
    // ingest border: conversion
    CONVERTS_NOTHING,
    // a source key the conversion takes nowhere and does not know to leave out
    UNPLACED_KEYS,
    MISSING_COMPANION_ROLE,
    DOUBLE_ENCODE,
    REMEDY_FROM_TARGET,
    GOLDEN_MISMATCH,
    PLACEMENT_UNFIT,
    CONVERT_SIZE_CAP,
    SEAM_UNBANKED,
    // An adapter factor targets a module the reviewed converter cannot map; dropping it
    // would change the adapter.
    ADAPTER_TARGET_UNSUPPORTED,
    // ingest border: the temporary candidate transaction
    QUOTA_EXHAUSTED,
    ROOT_ABSENT,
    TRANSACTION_CONFLICT,
    TRANSACTION_CLOSED,
    WRITER_FENCED,
    ARTIFACT_INCOMPLETE,
    DISPOSITION_CONFLICT,
    // reads, leases and fill (tfs-005)
    BUFFER_SIZE,
    SHORT_READ,
    LEASE_NOT_COVERED,
    LEASE_REVOKED,
    TRAVERSAL_INCOMPLETE,
    TRAVERSAL_ORDER_MISMATCH,
    CONSTRUCTION_ORDER_REQUIRED,
    SLOT_STARVED,
    FD_HEADROOM,
    PROJECTION_WEIGHT_PATH,
    BLOB_NOT_RETAINED,
    // request-time fit
    MISSING_COMPONENT,
    // Stamp and the hermetic verifier
    STAMP_MISMATCH,
    EVIDENCE_NOT_RESIDENT,
    VERIFIER_OUTPUT_INCOMPLETE,
    // roots, holds and GC (tfs-006)
    CENSUS_INCOMPLETE,
    STORE_BUSY,
    DURABILITY_UNPROVEN,
    // reclamation (tfs-065): choosing what to stop naming, so a collection can free it
    // This store was never given a disk budget, and having one is the whole opt-in.
    RECLAIM_NOT_PERMITTED,
    // Dropping everything droppable still would not free what was asked for. The honest
    // answer to "this does not fit" is that it does not fit -- never a plan that empties
    // the store and fails anyway.
    RECLAIM_INSUFFICIENT,
    // the ingest durability journal (tfs-057): a chain that is not this conversion's is
    // discarded whole, never partially adopted
    JOURNAL_STALE,
    // transport (tfs-049): the one byte mover; every byte it moves still enters put_stream
    SOURCE_NOT_ALLOWED,
    REDIRECT_REFUSED,
    HUB_UNREACHABLE,
    HUB_REFUSED,
    // a source origin (Hugging Face, Civitai, a URL) answered what an ask cannot use
    ORIGIN_REFUSED,
    TLS_UNTRUSTED,
    REF_NOT_FOUND,
    CREDENTIAL_REQUIRED,
    TRANSFER_FAILED,
    DEADLINE_EXCEEDED,
    // ensure: an attempt that landed nothing. Retrying an attempt that made progress is
    // resumption; retrying one that made none is a loop.
    STALLED,
    // repository graph
    REPOSITORY_FULL,
    REPOSITORY_CONFLICT,
    REPOSITORY_ABSENT,
    CHECKPOINT_CONFLICT,
    CHECKPOINT_ABSENT,
    CHECKPOINT_REFERENCED,
    RELEASE_CONFLICT,
    REVISION_ABSENT,
];

/// A refusal: its code and a detail naming the first disagreeing thing.
#[derive(Debug, Clone)]
pub struct Refusal {
    pub code: Code,
    pub detail: String,
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code.as_str(), self.detail)
    }
}

impl std::error::Error for Refusal {}

/// A result that fails with a `Refusal`.
pub type Result<T> = std::result::Result<T, Refusal>;

/// Returns `Err` with a refusal of this code and detail.
pub fn refuse<T>(code: Code, detail: impl Into<String>) -> Result<T> {
    Err(Refusal {
        code,
        detail: detail.into(),
    })
}

/// Whether `error` indicates an exhausted file-descriptor table (`EMFILE` / `ENFILE`).
fn fd_table_full(error: &std::io::Error) -> bool {
    #[cfg(unix)]
    {
        matches!(error.raw_os_error(), Some(libc::EMFILE | libc::ENFILE))
    }
    #[cfg(not(unix))]
    {
        let _ = error;
        false
    }
}

/// Whether `error` indicates disk space or quota exhaustion (`ENOSPC` / `EDQUOT`).
fn quota_or_space(error: &std::io::Error) -> bool {
    if matches!(
        error.kind(),
        std::io::ErrorKind::StorageFull | std::io::ErrorKind::QuotaExceeded
    ) {
        return true;
    }
    #[cfg(unix)]
    {
        matches!(error.raw_os_error(), Some(libc::ENOSPC | libc::EDQUOT))
    }
    #[cfg(not(unix))]
    {
        false
    }
}

/// Whether the disk itself failed, or something around it.
pub fn io_code(error: &std::io::Error) -> Code {
    // Linux says what its block layer calls the failure. An NVMe drive's write fault, and one that only reads any more, are ENODATA.
    // Not ETIMEDOUT, which the network gives too.
    #[cfg(target_os = "linux")]
    let disk = matches!(
        error.raw_os_error(),
        Some(
            libc::EIO
                | libc::ENODATA
                | libc::EREMOTEIO
                | libc::EILSEQ
                | libc::ENOLINK
                | libc::ENODEV
        )
    );
    #[cfg(all(unix, not(target_os = "linux")))]
    let disk = error.raw_os_error() == Some(libc::EIO);
    // ERROR_CRC, ERROR_WRITE_FAULT, ERROR_READ_FAULT, ERROR_IO_DEVICE
    #[cfg(not(unix))]
    let disk = matches!(error.raw_os_error(), Some(23 | 29 | 30 | 1117));
    match disk || error.kind() == std::io::ErrorKind::ReadOnlyFilesystem {
        true => Code::DISK_FAILED,
        false => Code::IO_FAILED,
    }
}

/// An I/O failure, classified: out of space and denied access need a change outside before a
/// retry, so they are named apart from other failures (tfs-064).
pub fn classify_io(what: impl AsRef<str>, e: impl Into<std::io::Error>) -> Refusal {
    let e = e.into();
    // A full descriptor table is the process's shortage, not the Store's: every open in
    // the Store says so the same way, and a transfer treats it as backpressure.
    if fd_table_full(&e) {
        return Refusal {
            code: Code::FD_HEADROOM,
            detail: format!("{}: no file descriptor ({e})", what.as_ref()),
        };
    }
    if quota_or_space(&e) {
        return Refusal {
            code: Code::CAPACITY_EXHAUSTED,
            detail: format!("{}: the filesystem is full ({e})", what.as_ref()),
        };
    }
    Refusal {
        code: match e.kind() {
            std::io::ErrorKind::PermissionDenied => Code::PERMISSION_DENIED,
            _ => io_code(&e),
        },
        detail: format!("{}: {e}", what.as_ref()),
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    #[test]
    fn a_failing_drive_is_told_from_the_network_and_a_full_disk() {
        let code = |number| classify_io("a", std::io::Error::from_raw_os_error(number)).code;
        // EIO, ENODEV, EROFS, ENODATA, ENOLINK, EILSEQ, EREMOTEIO
        for number in [5, 19, 30, 61, 67, 84, 121] {
            assert_eq!(code(number), Code::DISK_FAILED, "{number}");
        }
        // ECONNRESET, ETIMEDOUT
        for number in [104, 110] {
            assert_eq!(code(number), Code::IO_FAILED, "{number}");
        }
        assert_eq!(code(28), Code::CAPACITY_EXHAUSTED);
    }
}
