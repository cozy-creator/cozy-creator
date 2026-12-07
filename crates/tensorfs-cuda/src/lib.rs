//! CUDA staging, Varena working buffers, prebuilt AOT decode kernels, and GPU H2D ceilings,
//! built on top of pure-CPU `tensorfs::io` via [`tensorfs::io::FillDestination`].
#![deny(unreachable_pub)]
#![deny(unsafe_code, clippy::undocumented_unsafe_blocks)]

pub mod cuda;
pub mod decode;
mod device;
pub mod kernels;
#[cfg(unix)]
pub(crate) mod metrics;

use std::path::Path;

use tensorfs::failure::{Failure, Kind};
use tensorfs::io::{
    self, Ceiling, Cold, Copy, FillDestination, Issued, ReadControl, ReadOpts, ReadStats,
};

pub use device::DeviceBuffer;
#[cfg(feature = "fault-hooks")]
pub use device::fail_pieces;

/// [`FillDestination`] implementation backed by the bounded pinned-host CUDA staging engine.
#[derive(Clone, Copy, Debug, Default)]
pub struct CudaFill;

impl FillDestination for CudaFill {
    #[allow(unsafe_code)]
    unsafe fn fill(
        &self,
        copies: &[(usize, Copy<'_>)],
        cold: &[Cold],
        opts: &ReadOpts,
        staged_host: bool,
        issued: Option<Issued<'_>>,
        cancel: Option<&ReadControl>,
    ) -> Result<ReadStats, io::Error> {
        // SAFETY: delegated from `tensorfs::io::read_with` under its ownership/completion contract.
        unsafe { device::fill(copies, cold, opts, staged_host, issued, cancel) }
    }
}

/// Remaining host page-cache budget admitted by `varena::ledger`, clamped to `0` when over budget.
pub fn host_cache_budget() -> u64 {
    let room = varena::ledger::host::admission(&varena::ledger::host::budget());
    u64::try_from(room).unwrap_or(0)
}

/// Populate `opts.cache_budget` from `varena::ledger` when `opts.direct` is enabled and no explicit
/// budget was provided.
pub fn read_opts(opts: &ReadOpts) -> ReadOpts {
    let mut opts = opts.clone();
    if opts.direct && opts.cache_budget.is_none() {
        opts.cache_budget = Some(host_cache_budget());
    }
    opts
}

/// Classify a CUDA/Varena error into TensorFS's typed [`Failure`] taxonomy.
pub fn failure(error: cuda::Error) -> Failure {
    let kind = match &error {
        cuda::Error::Allocation(varena::Error::OutOfMemory { .. }) => Kind::DeviceMemory,
        cuda::Error::Allocation(varena::Error::Unsupported(_)) | cuda::Error::CudaUnavailable(_) => {
            Kind::Unsupported
        }
        cuda::Error::Cuda { code, .. } if *code == cuda::ERROR_OUT_OF_MEMORY => Kind::DeviceMemory,
        _ => Kind::Io,
    };
    Failure {
        kind,
        detail: error.to_string(),
    }
}

/// Classify an `std::io::Error` that may wrap a [`cuda::Error`] into TensorFS's [`Failure`].
pub fn io_failure(error: std::io::Error) -> Failure {
    if let Some(cuda) = error
        .get_ref()
        .and_then(|cause| cause.downcast_ref::<cuda::Error>())
    {
        return failure(cuda.clone());
    }
    Failure::from(error)
}

#[cfg(feature = "net")]
fn store_failure(error: tensorfs::store::Error) -> Failure {
    if let tensorfs::store::Error::Io { source, .. } = &error {
        if let Some(cuda) = source
            .get_ref()
            .and_then(|cause| cause.downcast_ref::<cuda::Error>())
        {
            return failure(cuda.clone());
        }
    }
    Failure::from(error)
}

/// `[ptr, ptr + len)` registered with this device's context: a copy from it is one DMA.
///
/// # Safety
/// The range stays mapped until the guard is released, and every copy from it finishes first.
#[allow(unsafe_code)]
pub unsafe fn register(device: i32, ptr: *mut u8, len: usize) -> cuda::Result<cuda::HostPin> {
    // SAFETY: this function's own contract.
    unsafe { device::register(device, ptr, len) }
}

/// `[ptr, ptr + len)` registered with this device's context and mapped for it, with the address
/// the device reads it at: a kernel may read and write it in place.
///
/// # Safety
/// As `register`, and nothing reaches the range through the device once the guard is released.
#[allow(unsafe_code)]
pub unsafe fn register_mapped(
    device: i32,
    ptr: *mut u8,
    len: usize,
) -> cuda::Result<(cuda::HostPin, u64)> {
    // SAFETY: this function's own contract.
    unsafe { device::register_mapped(device, ptr, len) }
}

/// What `device` reports for reading registered host memory at the host's own address
/// (`CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM`): non-zero where it can.
pub fn host_pointer_attribute(device: i32) -> cuda::Result<i32> {
    device::host_pointer_attribute(device)
}

/// Check completion of this device's engine streams and retained decode work. No driver,
/// context or staging pool is initialized if this process has never made an engine for it.
/// A producer's own stream must be checked separately before its owner is released.
pub fn drain(device: i32) -> cuda::Result<()> {
    device::drain(device)
}

/// What reads from `path`'s volume (and, with `device`, pinned H2D copies to that GPU) can reach.
pub fn ceiling(device: Option<i32>, path: &Path) -> std::io::Result<Ceiling> {
    #[cfg(unix)]
    let gpu = device
        .map(|device| {
            metrics::h2d(device).ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::Unsupported,
                    format!("CUDA device {device} has no measurable H2D ceiling"),
                )
            })
        })
        .transpose()?;
    #[cfg(not(unix))]
    let gpu: Option<(f64, u32)> = if device.is_some() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "H2D ceiling is unavailable on this platform",
        ));
    } else {
        None
    };
    let (disk_gbps, disk_direct) = io::disk(path)?;
    Ok(Ceiling {
        disk_gbps,
        disk_direct,
        h2d_gbps: gpu.map(|g| g.0),
        streams: gpu.map(|g| g.1),
    })
}

/// Run `copies` through the read engine with CUDA device support and host-admission-aware
/// `O_DIRECT` budgeting.
///
/// # Safety
/// Same source/destination ownership, non-overlap, and checked completion contract as
/// [`tensorfs::io::read`]. After a CUDA error, retain all device destinations and direct
/// host/device source owners until [`drain`] succeeds for every participating device and
/// producer streams are also checked complete.
#[allow(unsafe_code)]
pub unsafe fn read(copies: &[Copy<'_>], opts: &ReadOpts) -> Result<ReadStats, io::Error> {
    let opts = read_opts(opts);
    // SAFETY: the caller's contract matches `read_with` and `CudaFill`.
    unsafe { io::read_with(copies, &opts, false, None, None, Some(&CudaFill)) }
}

/// Like [`read`], staging temporary host sources into bounded engine-owned slots.
///
/// # Safety
/// Same destination/source ownership contract as [`read`].
#[allow(unsafe_code)]
pub(crate) unsafe fn read_staged(
    copies: &[Copy<'_>],
    opts: &ReadOpts,
    issued: Option<Issued<'_>>,
) -> Result<ReadStats, io::Error> {
    let opts = read_opts(opts);
    // SAFETY: the caller's contract matches `read_with` and `CudaFill`.
    unsafe { io::read_with(copies, &opts, true, issued, None, Some(&CudaFill)) }
}

/// Fill caller-owned host or device destinations from a [`tensorfs::Checkpoint`].
///
/// # Safety
/// Same ownership and checked completion contract as [`read`].
#[cfg(feature = "net")]
#[allow(unsafe_code)]
pub unsafe fn read_into(
    checkpoint: &tensorfs::Checkpoint,
    targets: &[io::Target<'_>],
    opts: &ReadOpts,
) -> tensorfs::Result<ReadStats> {
    let opts = read_opts(opts);
    // SAFETY: the caller supplies and retains every target under `read`'s contract.
    unsafe { tensorfs::raw::read_into_store_with(checkpoint, targets, &opts, Some(&CudaFill)) }
        .map_err(store_failure)
}

/// Helpers for driving [`tensorfs::io::source::Source`] with CUDA device destinations and
/// `varena::ledger` host-admission `O_DIRECT` budgeting.
pub mod source {
    use tensorfs::io::source::{self, IoTally, Item, Mode, Placement, Source};
    use tensorfs::io::{Dst, Issued, ReadControl, ReadStats};

    use crate::{host_cache_budget, CudaFill};

    /// Transfer a single placement range through the CUDA-enabled engine.
    ///
    /// # Safety
    /// As [`Source::read_items`].
    #[allow(unsafe_code)]
    pub unsafe fn read_items(
        source: &Source,
        items: &[Item],
        origin: u64,
        dst: Dst,
        threads: usize,
        mode: Mode,
        tally: &IoTally,
    ) -> source::Result<ReadStats> {
        // SAFETY: inherited from caller.
        unsafe {
            read_placements(
                source,
                &[Placement { items, origin, dst }],
                threads,
                mode,
                tally,
                None,
            )
        }
    }

    /// Transfer multiple placement ranges through the CUDA-enabled engine.
    ///
    /// # Safety
    /// As [`Source::read_placements`].
    #[allow(unsafe_code)]
    pub unsafe fn read_placements(
        source: &Source,
        placements: &[Placement<'_>],
        threads: usize,
        mode: Mode,
        tally: &IoTally,
        issued: Option<Issued<'_>>,
    ) -> source::Result<ReadStats> {
        // SAFETY: inherited from caller.
        unsafe {
            source.read_placements_with(
                placements,
                threads,
                mode,
                tally,
                issued,
                None,
                Some(host_cache_budget()),
                Some(&CudaFill),
            )
        }
    }

    /// Transfer multiple placement ranges with cooperative cancellation through the CUDA-enabled engine.
    ///
    /// # Safety
    /// As [`Source::read_placements_cancelable`].
    #[allow(unsafe_code)]
    pub unsafe fn read_placements_cancelable(
        source: &Source,
        placements: &[Placement<'_>],
        threads: usize,
        mode: Mode,
        tally: &IoTally,
        cancel: &ReadControl,
    ) -> source::Result<ReadStats> {
        // SAFETY: inherited from caller.
        unsafe {
            source.read_placements_with(
                placements,
                threads,
                mode,
                tally,
                None,
                Some(cancel),
                Some(host_cache_budget()),
                Some(&CudaFill),
            )
        }
    }
}
