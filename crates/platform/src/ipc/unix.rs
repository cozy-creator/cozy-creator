//! Unix: Unix sockets.
use crate::{Error, Result, process::Exact};
use rustix::{
    event::{PollFd, PollFlags},
    io::Errno,
};
use std::{
    os::{
        fd::AsFd,
        unix::net::{UnixListener, UnixStream},
    },
    path::Path,
};

/// One end of a connected Unix socket.
pub type LocalStream = UnixStream;

/// A listener at a path an executor dials.
pub struct LocalListener(UnixListener);

impl LocalListener {
    /// Listens on a Unix socket at `path`.
    pub fn bind(path: &Path) -> Result<Self> {
        UnixListener::bind(path)
            .map(Self)
            .map_err(Error::io("listen", path))
    }

    pub fn accept(&self) -> Result<LocalStream> {
        Ok(self.0.accept().map_err(Error::os("accept"))?.0)
    }

    /// A dialer, or `None` once `process` has ended first: woken by the kernel, never a timer.
    pub fn accept_unless(&self, process: &Exact) -> Result<Option<LocalStream>> {
        loop {
            let mut poll = [
                PollFd::new(&self.0, PollFlags::IN),
                PollFd::new(process, PollFlags::IN),
            ];
            match rustix::event::poll(&mut poll, None) {
                Err(Errno::INTR) => continue,
                Err(error) => return Err(Error::os("wait for a dialer")(error.into())),
                Ok(_) => {}
            }
            if poll[0].revents().contains(PollFlags::IN) {
                return self.accept().map(Some);
            }
            if !poll[1].revents().is_empty() {
                return Ok(None);
            }
        }
    }

    /// Like [`Self::accept_unless`], bounded by `timeout` so a peer that fails to dial after
    /// acknowledging cannot wedge the caller indefinitely. Returns `Err` (`TimedOut`) on expiry.
    pub fn accept_unless_timeout(
        &self,
        process: &Exact,
        timeout: std::time::Duration,
    ) -> Result<Option<LocalStream>> {
        let deadline = std::time::Instant::now() + timeout;
        loop {
            let remaining = deadline.saturating_duration_since(std::time::Instant::now());
            let ts = rustix::event::Timespec {
                tv_sec: remaining.as_secs() as _,
                tv_nsec: remaining.subsec_nanos() as _,
            };
            let mut poll = [
                PollFd::new(&self.0, PollFlags::IN),
                PollFd::new(process, PollFlags::IN),
            ];
            match rustix::event::poll(&mut poll, Some(&ts)) {
                Err(Errno::INTR) => continue,
                Err(error) => return Err(Error::os("wait for a dialer")(error.into())),
                Ok(0) => {
                    return Err(Error::os("wait for a dialer")(std::io::Error::new(
                        std::io::ErrorKind::TimedOut,
                        format!("timed out after {timeout:?} waiting for lane dialer"),
                    )));
                }
                Ok(_) => {}
            }
            if poll[0].revents().contains(PollFlags::IN) {
                return self.accept().map(Some);
            }
            if !poll[1].revents().is_empty() {
                return Ok(None);
            }
        }
    }
}

impl AsFd for LocalListener {
    fn as_fd(&self) -> std::os::fd::BorrowedFd<'_> {
        self.0.as_fd()
    }
}

/// Connects to a Unix socket listening at `path`.
pub fn connect(path: &Path) -> Result<LocalStream> {
    UnixStream::connect(path).map_err(Error::io("connect", path))
}

/// Two connected ends.
pub fn pair() -> Result<(LocalStream, LocalStream)> {
    Ok(LocalStream::pair()?)
}
