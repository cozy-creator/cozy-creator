//! Platform facade for `durable`: a single `#[cfg]` switch selecting Unix or Windows.
#[cfg(unix)]
#[path = "unix.rs"]
mod imp;
#[cfg(windows)]
#[path = "windows.rs"]
mod imp;

pub(super) use imp::*;
