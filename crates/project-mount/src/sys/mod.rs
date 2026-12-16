//! Platform facade for `project-mount`: a single `#[cfg]` switch selecting Linux, macOS, or Windows.
use crate::{Provider, Zeroizing};
use std::{io, path::PathBuf};

#[cfg(unix)]
mod unix_common;

#[cfg(target_os = "linux")]
#[path = "linux.rs"]
mod imp;
#[cfg(target_os = "macos")]
#[path = "macos.rs"]
mod imp;
#[cfg(windows)]
#[path = "windows.rs"]
mod imp;

pub(crate) use imp::*;

#[allow(dead_code)]
pub(crate) struct NativeServeRequest {
    pub(crate) provider: Provider,
    pub(crate) backing: PathBuf,
    pub(crate) view: PathBuf,
    pub(crate) secret: Zeroizing<Vec<u8>>,
    pub(crate) parent: platform::process::Exact,
    pub(crate) input: io::Stdin,
    pub(crate) guard: ViewGuard,
    pub(crate) read_only: bool,
}

#[allow(dead_code)]
pub(crate) struct NativeDetachedRequest {
    pub(crate) provider: Provider,
    pub(crate) backing: PathBuf,
    pub(crate) view: PathBuf,
    pub(crate) secret: Zeroizing<Vec<u8>>,
    pub(crate) parent: platform::process::Exact,
    pub(crate) guard: ViewGuard,
    pub(crate) read_only: bool,
    pub(crate) listener: platform::ipc::LocalListener,
    pub(crate) token_digest: [u8; 32],
    pub(crate) idle_timeout_s: u64,
    pub(crate) idle_deadline_ms: Option<i64>,
    pub(crate) hard_deadline_ms: Option<i64>,
    pub(crate) socket_path: PathBuf,
    pub(crate) record_path: PathBuf,
}
