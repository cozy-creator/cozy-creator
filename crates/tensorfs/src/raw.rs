//! Advanced interop shared by language bindings and placement integrations.
//! Ordinary Rust clients drive async work on their own runtime.

use std::sync::Arc;

use crate::{Failure, Result};

pub use crate::session::PartData;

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
