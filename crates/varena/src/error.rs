//! Error and result types for `varena::GpuMemoryManager`.
#![forbid(unsafe_code)]

use std::fmt;

/// Result alias for `varena` operations.
pub type Result<T> = std::result::Result<T, Error>;

/// Typed GPU memory management errors.
#[derive(Debug, Clone)]
pub enum Error {
    /// Physical VRAM exhausted even after running all 4 reclaim rungs.
    OutOfMemory { requested_bytes: usize },
    /// Attempted to physically map or reclaim on a capturing stream (`var-048`).
    CaptureMap { requested_bytes: usize },
    /// Local VRAM budget / cap exhausted.
    Exhausted {
        requested_bytes: usize,
        available_bytes: usize,
    },
    /// Another process on a shared GPU is occupying VRAM so live driver free memory cannot
    /// satisfy this request even though this manager still has local cap headroom.
    /// This is a typed wait / yield signal — NOT an `OutOfMemory` (`var-048`).
    ForeignMemoryPressure {
        requested_bytes: usize,
        available_driver_bytes: usize,
        cap_remaining_bytes: usize,
        foreign_used_bytes: usize,
    },
    /// Attempted to unmap or free pages currently registered with NCCL (`var-047`).
    NcclPinned { va: u64, bytes: usize },
    /// Minimum atomic requirement exceeds physical GPU capacity.
    InsufficientPhysicalVram {
        required_bytes: usize,
        available_bytes: usize,
    },
    /// Sticky CUDA device fault (ECC, illegal address, launch failure, etc.).
    DeviceFault { operation: &'static str, code: i32 },
    /// CUDA driver call failure.
    Cuda { operation: &'static str, code: i32 },
    /// Device is poisoned; reservations are retained for safety.
    Poisoned(String),
    /// Region is already being filled by another thread or worker.
    Busy,
    /// Residency changes are forbidden during CUDA graph capture.
    CaptureActive,
    /// Invalid argument or state transition.
    Invalid(&'static str),
    /// CUDA VMM or driver feature unavailable on this host/device.
    Unsupported(String),
    /// Source fill or D2H capture failure.
    Source {
        status: i32,
        detail: String,
        bytes: u64,
    },
}

impl Error {
    /// Returns `true` for local capacity / OOM failures that may be recovered via reclaim or
    /// step-down. Intentionally returns `false` for [`Self::ForeignMemoryPressure`] (typed wait)
    /// and [`Self::NcclPinned`].
    #[inline]
    pub fn is_oom(&self) -> bool {
        matches!(
            self,
            Self::OutOfMemory { .. }
                | Self::Exhausted { .. }
                | Self::InsufficientPhysicalVram { .. }
                | Self::Cuda { code: 2, .. }
        )
    }

    /// Returns `true` if this error is a typed foreign-process VRAM pressure wait signal on a
    /// shared GPU (`var-048`).
    #[inline]
    pub fn is_foreign_pressure(&self) -> bool {
        matches!(self, Self::ForeignMemoryPressure { .. })
    }

    /// Returns `true` when `code` is a sticky fatal CUDA Driver API `CUresult` after which
    /// the current process's CUDA context cannot safely execute further GPU work until process exit.
    #[inline]
    pub const fn is_sticky_cu_result(code: i32) -> bool {
        matches!(
            code,
            214 | 700 | 702 | 709 | 710 | 714 | 715 | 716 | 717 | 718 | 719 | 721 | 999
        )
    }

    /// Returns `true` when `code` is a CUDA Driver stream-capture status code (`900..=908`,
    /// including `CUDA_ERROR_STREAM_CAPTURE_IMPLICIT` and `CUDA_ERROR_CAPTURED_EVENT`).
    #[inline]
    pub const fn is_capture_cu_result(code: i32) -> bool {
        matches!(code, 900..=908)
    }

    /// Returns `true` only for genuine sticky CUDA context faults or internal accounting
    /// invariant corruption that require poisoning the [`crate::GpuMemoryManager`].
    /// Non-sticky user, OOM, or stream-capture errors intentionally return `false`.
    #[inline]
    pub fn should_poison_manager(&self) -> bool {
        match self {
            Self::DeviceFault { .. } | Self::Poisoned(_) => true,
            Self::Cuda { code, .. } => Self::is_sticky_cu_result(*code),
            _ => false,
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfMemory { requested_bytes } => {
                write!(f, "CUDA VRAM exhausted allocating {requested_bytes} bytes")
            }
            Self::CaptureMap { requested_bytes } => {
                write!(
                    f,
                    "CUDA graph capture active: refusing to map or reclaim {requested_bytes} bytes"
                )
            }
            Self::Exhausted {
                requested_bytes,
                available_bytes,
            } => write!(
                f,
                "VRAM budget exhausted: requested {requested_bytes} bytes, available {available_bytes} bytes"
            ),
            Self::ForeignMemoryPressure {
                requested_bytes,
                available_driver_bytes,
                cap_remaining_bytes,
                foreign_used_bytes,
            } => write!(
                f,
                "foreign GPU memory pressure on shared GPU: requested {requested_bytes} bytes, driver free {available_driver_bytes} bytes, local cap remaining {cap_remaining_bytes} bytes, foreign used {foreign_used_bytes} bytes"
            ),
            Self::NcclPinned { va, bytes } => write!(
                f,
                "cannot unmap or free NCCL-registered range 0x{va:x} ({bytes} bytes) until deregistered"
            ),
            Self::InsufficientPhysicalVram {
                required_bytes,
                available_bytes,
            } => write!(
                f,
                "insufficient physical VRAM: minimum atomic requirement {required_bytes} bytes exceeds {available_bytes} bytes available"
            ),
            Self::DeviceFault { operation, code } => {
                write!(f, "CUDA device fault in {operation}: CUresult {code}")
            }
            Self::Cuda { operation, code } => {
                write!(f, "CUDA driver failure in {operation}: CUresult {code}")
            }
            Self::Poisoned(reason) => write!(f, "device poisoned; reservations retained: {reason}"),
            Self::Busy => write!(f, "region is already being filled"),
            Self::CaptureActive => write!(
                f,
                "residency changes are forbidden during CUDA graph capture"
            ),
            Self::Invalid(msg) => write!(f, "invalid varena operation: {msg}"),
            Self::Unsupported(msg) => write!(f, "CUDA VMM unavailable: {msg}"),
            Self::Source { detail, .. } => write!(f, "{detail}"),
        }
    }
}

impl std::error::Error for Error {}
