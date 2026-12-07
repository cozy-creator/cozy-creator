//! Advanced interop shared by language bindings and placement integrations.
//! Ordinary Rust clients drive async work on their own runtime.

use std::sync::Arc;

use crate::{Failure, Result};

pub use crate::session::PartData;

/// Fill caller-owned host destinations through the pure-CPU byte engine.
///
/// # Safety
/// Every source and destination must satisfy [`crate::io::read`]'s ownership and
/// pointer requirements.
#[allow(unsafe_code)]
pub unsafe fn read_into(
    checkpoint: &crate::Checkpoint,
    targets: &[crate::io::Target<'_>],
    options: &crate::io::ReadOpts,
) -> Result<crate::io::ReadStats> {
    // SAFETY: the caller supplies and retains every target under the contract above.
    unsafe { checkpoint.read_into_raw(targets, options) }
}

/// Fill caller-owned destinations through the byte engine, routing non-host targets through
/// `destination` (such as `tensorfs_cuda::CudaFill`) and returning the raw store error so GPU
/// backends can classify driver/allocator failures directly.
///
/// # Safety
/// Every source and destination must satisfy [`crate::io::read_with`]'s ownership and
/// pointer requirements.
#[allow(unsafe_code)]
pub unsafe fn read_into_store_with(
    checkpoint: &crate::Checkpoint,
    targets: &[crate::io::Target<'_>],
    options: &crate::io::ReadOpts,
    destination: Option<&dyn crate::io::FillDestination>,
) -> crate::store::Result<crate::io::ReadStats> {
    // SAFETY: the caller supplies and retains every target under the contract above.
    unsafe { checkpoint.read_into_store_with(targets, options, destination) }
}

// For the Python binding only: runs `future` on the process-owned driver. Importing the
// binding neither calls it nor starts native workers.
#[doc(hidden)]
pub fn block_on<T>(future: impl std::future::Future<Output = Result<T>>) -> Result<T> {
    runtime()?.block_on(future)
}

pub(crate) fn runtime() -> Result<Arc<tokio::runtime::Runtime>> {
    crate::fetch::runtime().map_err(|error| {
        let detail = error.detail.clone();
        Failure {
            detail,
            ..Failure::from(error)
        }
    })
}
