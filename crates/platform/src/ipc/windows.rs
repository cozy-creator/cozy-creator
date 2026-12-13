//! Windows: named pipes, byte mode, opened overlapped so a read on one clone never waits behind a
//! write on another (a synchronous pipe handle serializes them). Only this user may open them,
//! and never from another computer. A path names its pipe by the hash of its text.
#![allow(unsafe_code)]
use crate::{Error, Result, process::Exact};
use sha2::{Digest, Sha256};
use std::{
    io, mem,
    os::windows::io::{
        AsHandle, AsRawHandle, BorrowedHandle, FromRawHandle, IntoRawHandle, OwnedHandle, RawHandle,
    },
    path::Path,
    ptr,
    sync::Mutex,
};
use windows_sys::Win32::{
    Foundation::{
        DUPLICATE_SAME_ACCESS, DuplicateHandle, ERROR_BROKEN_PIPE, ERROR_IO_PENDING, ERROR_NO_DATA,
        ERROR_OPERATION_ABORTED, ERROR_PIPE_BUSY, ERROR_PIPE_CONNECTED, ERROR_PIPE_NOT_CONNECTED,
        GENERIC_READ, GENERIC_WRITE, HANDLE, HLOCAL, INVALID_HANDLE_VALUE, LocalFree,
        WAIT_OBJECT_0,
    },
    Security::{
        Authorization::{
            ConvertSidToStringSidW, ConvertStringSecurityDescriptorToSecurityDescriptorW,
            SDDL_REVISION_1,
        },
        GetTokenInformation, PSECURITY_DESCRIPTOR, SECURITY_ATTRIBUTES, TOKEN_QUERY, TOKEN_USER,
        TokenUser,
    },
    Storage::FileSystem::{
        CreateFileW, FILE_FLAG_FIRST_PIPE_INSTANCE, FILE_FLAG_OVERLAPPED, OPEN_EXISTING,
        PIPE_ACCESS_DUPLEX, ReadFile, SECURITY_IDENTIFICATION, SECURITY_SQOS_PRESENT, WriteFile,
    },
    System::{
        IO::{CancelIoEx, GetOverlappedResult, OVERLAPPED},
        Pipes::{
            ConnectNamedPipe, CreateNamedPipeW, GetNamedPipeClientProcessId,
            GetNamedPipeServerProcessId, NMPWAIT_WAIT_FOREVER, PIPE_READMODE_BYTE, PeekNamedPipe,
            PIPE_REJECT_REMOTE_CLIENTS, PIPE_TYPE_BYTE, PIPE_UNLIMITED_INSTANCES,
            PIPE_WAIT, WaitNamedPipeW,
        },
        Threading::{
            CreateEventW, GetCurrentProcess, INFINITE, OpenProcess, OpenProcessToken,
            PROCESS_DUP_HANDLE, PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_SYNCHRONIZE,
            WaitForMultipleObjects, WaitForSingleObject,
        },
    },
};

/// Which end this is: the listener's or the dialer's. The peer's process is read by side.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Side {
    Server,
    Client,
}

/// One end of a connected pipe. Read and Write each wait on their own event, so a clone may read
/// while this writes; two reads at once on one value are not supported.
#[derive(Debug)]
pub struct LocalStream {
    pipe: OwnedHandle,
    side: Side,
    reading: OwnedHandle,
    writing: OwnedHandle,
    /// A read or write that cannot finish at once is cancelled and answers `WouldBlock`.
    nonblocking: std::sync::atomic::AtomicBool,
    /// Shut down, by this handle or a clone: reads read the end, writes break.
    closed: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// How long a read waits before it answers `TimedOut`; 0: for ever.
    read_timeout_ms: std::sync::atomic::AtomicU32,
    /// How long a write waits before it answers `TimedOut`; 0: for ever.
    write_timeout_ms: std::sync::atomic::AtomicU32,
    /// The process on the other end, opened once ([`LocalStream::peer_process`]), and whether
    /// it was opened for duplication; shared by clones.
    peer: std::sync::Arc<std::sync::OnceLock<(OwnedHandle, bool)>>,
}

impl LocalStream {
    /// Connect once to a local pipe. A missing listener returns NotFound.
    pub fn connect(path: &Path) -> Result<Self> {
        let pipe = dial_once(&pipe_name(&path.to_string_lossy())).map_err(Error::io("connect", path))?;
        Self::new(pipe, Side::Client).map_err(Error::io("connect", path))
    }

    fn new(pipe: OwnedHandle, side: Side) -> io::Result<Self> {
        Self::sharing(pipe, side, std::sync::Arc::default(), std::sync::Arc::default())
    }

    fn sharing(
        pipe: OwnedHandle,
        side: Side,
        closed: std::sync::Arc<std::sync::atomic::AtomicBool>,
        peer: std::sync::Arc<std::sync::OnceLock<(OwnedHandle, bool)>>,
    ) -> io::Result<Self> {
        Ok(Self {
            pipe,
            side,
            reading: event()?,
            writing: event()?,
            nonblocking: std::sync::atomic::AtomicBool::new(false),
            closed,
            read_timeout_ms: std::sync::atomic::AtomicU32::new(0),
            write_timeout_ms: std::sync::atomic::AtomicU32::new(0),
            peer,
        })
    }

    /// Another handle on the same pipe, for a reader thread while this one writes.
    pub fn try_clone(&self) -> io::Result<Self> {
        Self::sharing(
            self.pipe.try_clone()?,
            self.side,
            self.closed.clone(),
            self.peer.clone(),
        )
    }

    /// Ends the stream as a socket's shutdown does, whatever `how`: the listener's end
    /// disconnects its dialer, so a read waiting on any clone of either end returns; later reads
    /// here read the end and writes break.
    pub fn shutdown(&self, _how: std::net::Shutdown) -> io::Result<()> {
        use windows_sys::Win32::System::Pipes::DisconnectNamedPipe;
        self.closed
            .store(true, std::sync::atomic::Ordering::Release);
        // SAFETY: a live pipe handle; cancelling I/O that is not there does nothing.
        unsafe { CancelIoEx(raw(&self.pipe), ptr::null()) };
        if self.side == Side::Server {
            // SAFETY: as above, on the listener's end of the instance.
            unsafe { DisconnectNamedPipe(raw(&self.pipe)) };
        }
        Ok(())
    }

    fn closed(&self) -> bool {
        self.closed.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Whether a read or write that cannot finish at once answers `WouldBlock` instead of waiting.
    pub fn set_nonblocking(&self, nonblocking: bool) -> io::Result<()> {
        self.nonblocking
            .store(nonblocking, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    /// Sets the read timeout for this stream (`None` waits indefinitely; `Some(Duration::ZERO)`
    /// returns `InvalidInput`, matching `UnixStream::set_read_timeout`).
    pub fn set_read_timeout(&self, timeout: Option<std::time::Duration>) -> io::Result<()> {
        let ms = match timeout {
            None => 0,
            Some(dur) if dur.is_zero() => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "cannot set a 0 duration timeout",
                ));
            }
            Some(dur) => dur.as_millis().clamp(1, (INFINITE - 1) as u128) as u32,
        };
        self.read_timeout_ms
            .store(ms, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    /// Sets the write timeout for this stream (`None` waits indefinitely; `Some(Duration::ZERO)`
    /// returns `InvalidInput`, matching `UnixStream::set_write_timeout`).
    pub fn set_write_timeout(&self, timeout: Option<std::time::Duration>) -> io::Result<()> {
        let ms = match timeout {
            None => 0,
            Some(dur) if dur.is_zero() => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "cannot set a 0 duration timeout",
                ));
            }
            Some(dur) => dur.as_millis().clamp(1, (INFINITE - 1) as u128) as u32,
        };
        self.write_timeout_ms
            .store(ms, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    /// The process on the other end.
    pub(crate) fn peer_pid(&self) -> io::Result<u32> {
        let mut pid = 0u32;
        // SAFETY: a live pipe handle and a writable pid.
        let read = unsafe {
            match self.side {
                Side::Server => GetNamedPipeClientProcessId(raw(&self.pipe), &mut pid),
                Side::Client => GetNamedPipeServerProcessId(raw(&self.pipe), &mut pid),
            }
        };
        match read {
            0 => Err(io::Error::last_os_error()),
            _ => Ok(pid),
        }
    }

    /// The process on the other end, opened once and kept: the handle pins its pid, so every
    /// handle sent later lands in the process whose token [`LocalStream::peer_user`] read. It
    /// is opened for duplication where the OS allows that, else for queries only (a peer of
    /// higher integrity), and refused if the pipe broke first: then the pid may name a successor.
    pub(crate) fn peer_process(&self) -> io::Result<BorrowedHandle<'_>> {
        if self.peer.get().is_none() {
            let pid = self.peer_pid()?;
            let query = PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_SYNCHRONIZE;
            let opened = match open_process(pid, PROCESS_DUP_HANDLE | query) {
                Ok(process) => (process, true),
                Err(error) if error.kind() == io::ErrorKind::PermissionDenied => {
                    (open_process(pid, query)?, false)
                }
                Err(error) => return Err(error),
            };
            let mut waiting = 0u32;
            // SAFETY: a live pipe handle and a writable count; no buffer is read.
            let connected = unsafe {
                PeekNamedPipe(
                    raw(&self.pipe),
                    ptr::null_mut(),
                    0,
                    ptr::null_mut(),
                    &mut waiting,
                    ptr::null_mut(),
                )
            } != 0;
            if !connected {
                return Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    format!("the peer (pid {pid}) left before it was named"),
                ));
            }
            // A clone that opened it first wins; this one closes.
            let _ = self.peer.set(opened);
        }
        self.peer
            .get()
            .map(|(process, _)| process.as_handle())
            .ok_or_else(|| io::Error::other("the peer's process"))
    }

    /// Whether a handle can be duplicated into the peer; an error names a process of a higher
    /// integrity level, which this one can identify but not write into.
    pub(crate) fn peer_accepts_handles(&self) -> io::Result<()> {
        self.peer_process()?;
        if self.peer.get().is_some_and(|(_, dup)| *dup) {
            return Ok(());
        }
        Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "process {} runs at a higher integrity level than this one: it is identified, but no handle can be duplicated into it",
                self.peer_pid()?
            ),
        ))
    }

    /// The user the process on the other end runs as: its token's user SID, as text.
    pub(crate) fn peer_user(&self) -> io::Result<String> {
        token_user(self.peer_process()?.as_raw_handle())
    }

    fn read_into(&self, buf: &mut [u8]) -> io::Result<usize> {
        if self.closed() {
            return Ok(0);
        }
        let len = buf.len().min(u32::MAX as usize) as u32;
        let waits = match self
            .read_timeout_ms
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            _ if self.nonblocking() => Some(0),
            0 => None,
            ms => Some(ms),
        };
        let done = transfer(&self.pipe, &self.reading, waits, |overlapped| {
            // SAFETY: a live pipe, a writable buffer of `len` bytes and an OVERLAPPED that
            // outlives the operation (transfer waits for it).
            unsafe {
                ReadFile(
                    raw(&self.pipe),
                    buf.as_mut_ptr(),
                    len,
                    ptr::null_mut(),
                    overlapped,
                )
            }
        });
        match done {
            Ok(n) => Ok(n as usize),
            // The other end closed, or this one was shut down: the end of the stream.
            Err(error) if ended(&error) || self.closed() => Ok(0),
            Err(error) => Err(error),
        }
    }

    fn nonblocking(&self) -> bool {
        self.nonblocking.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn write_from(&self, buf: &[u8]) -> io::Result<usize> {
        if self.closed() {
            return Err(io::ErrorKind::BrokenPipe.into());
        }
        let len = buf.len().min(u32::MAX as usize) as u32;
        let waits = match self
            .write_timeout_ms
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            _ if self.nonblocking() => Some(0),
            0 => None,
            ms => Some(ms),
        };
        transfer(
            &self.pipe,
            &self.writing,
            waits,
            |overlapped| {
                // SAFETY: as in read_into, with a readable buffer.
                unsafe {
                    WriteFile(
                        raw(&self.pipe),
                        buf.as_ptr(),
                        len,
                        ptr::null_mut(),
                        overlapped,
                    )
                }
            },
        )
        .map(|n| n as usize)
    }
}

impl io::Read for LocalStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.read_into(buf)
    }
}

impl io::Read for &LocalStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.read_into(buf)
    }
}

impl io::Write for LocalStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.write_from(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl io::Write for &LocalStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.write_from(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl AsHandle for LocalStream {
    fn as_handle(&self) -> BorrowedHandle<'_> {
        self.pipe.as_handle()
    }
}

impl AsRawHandle for LocalStream {
    fn as_raw_handle(&self) -> RawHandle {
        self.pipe.as_raw_handle()
    }
}

impl From<LocalStream> for OwnedHandle {
    fn from(stream: LocalStream) -> Self {
        stream.pipe
    }
}

impl IntoRawHandle for LocalStream {
    fn into_raw_handle(self) -> RawHandle {
        self.pipe.into_raw_handle()
    }
}

/// A listener at a path an executor dials: one pipe instance waits for each dialer.
pub struct LocalListener {
    name: Vec<u16>,
    security: Security,
    next: Mutex<Option<OwnedHandle>>,
}

impl LocalListener {
    pub fn bind(path: &Path) -> Result<Self> {
        let security = Security::user_only().map_err(Error::os("secure a pipe"))?;
        let name = pipe_name(&path.to_string_lossy());
        let first = instance(&name, true, &security).map_err(Error::io("listen", path))?;
        Ok(Self {
            name,
            security,
            next: Mutex::new(Some(first)),
        })
    }

    /// Waits for the next dialer, retrying when a client connects and drops before
    /// `ConnectNamedPipe`.
    pub fn accept(&self) -> Result<LocalStream> {
        loop {
            match self.connect_one(None, INFINITE) {
                Err(Error::Os { source, .. })
                    if source.raw_os_error() == Some(ERROR_NO_DATA as i32) => {}
                Ok(Some(stream)) => return Ok(stream),
                Ok(None) => unreachable!("connect_one without a process handle never returns None"),
                Err(error) => return Err(error),
            }
        }
    }

    /// A dialer, or `None` once `process` has ended first: woken by the kernel, never a timer.
    pub fn accept_unless(&self, process: &Exact) -> Result<Option<LocalStream>> {
        loop {
            match self.connect_one(Some(process.as_handle()), INFINITE) {
                // A client connected and closed before ConnectNamedPipe. Discard that
                // instance; the next accept still observes the child's process handle.
                Err(Error::Os { source, .. })
                    if source.raw_os_error() == Some(ERROR_NO_DATA as i32) => {}
                result => return result,
            }
        }
    }

    /// Like [`Self::accept_unless`], bounded by `timeout` so a peer that fails to dial cannot
    /// wedge the caller indefinitely. Returns `Err` (`TimedOut`) on expiry.
    pub fn accept_unless_timeout(
        &self,
        process: &Exact,
        timeout: std::time::Duration,
    ) -> Result<Option<LocalStream>> {
        let deadline = std::time::Instant::now() + timeout;
        loop {
            let remaining_ms = deadline
                .saturating_duration_since(std::time::Instant::now())
                .as_millis()
                .min(u32::MAX as u128 - 1) as u32;
            match self.connect_one(Some(process.as_handle()), remaining_ms) {
                Err(Error::Os { source, .. })
                    if source.raw_os_error() == Some(ERROR_NO_DATA as i32) => {}
                result => return result,
            }
        }
    }

    fn connect_one(
        &self,
        unless: Option<BorrowedHandle<'_>>,
        timeout_ms: u32,
    ) -> Result<Option<LocalStream>> {
        let mut next = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let pipe = match next.take() {
            Some(pipe) => pipe,
            None => instance(&self.name, false, &self.security).map_err(Error::os("listen"))?,
        };
        let signal = event().map_err(Error::os("accept"))?;
        let mut overlapped = OVERLAPPED { hEvent: raw(&signal), ..Default::default() };
        // SAFETY: a live pipe instance and an OVERLAPPED that outlives the wait below.
        let connected = unsafe { ConnectNamedPipe(raw(&pipe), &mut overlapped) } != 0;
        let error = io::Error::last_os_error();
        let ready = connected
            || match error.raw_os_error().map(|code| code as u32) {
                // The dialer came between the instance and this call.
                Some(ERROR_PIPE_CONNECTED) => true,
                Some(ERROR_IO_PENDING) => {
                    let mut handles = vec![raw(&signal)];
                    if let Some(process) = unless {
                        handles.push(process.as_raw_handle());
                    }
                    // SAFETY: live handles and their count.
                    let woke = unsafe {
                        WaitForMultipleObjects(handles.len() as u32, handles.as_ptr(), 0, timeout_ms)
                    };
                    if woke != WAIT_OBJECT_0 {
                        // The process ended first (or the wait timed out / failed): stop the
                        // pending connect and wait for it to stop, so OVERLAPPED is never written.
                        // SAFETY: the operation started above on this pipe.
                        unsafe { CancelIoEx(raw(&pipe), &overlapped) };
                        let mut n = 0u32;
                        // SAFETY: as above; waits for the cancellation to land.
                        unsafe { GetOverlappedResult(raw(&pipe), &overlapped, &mut n, 1) };
                        *next = Some(pipe);
                        const WAIT_TIMEOUT_VAL: u32 = 258;
                        return match woke {
                            x if x == WAIT_OBJECT_0 + 1 => Ok(None),
                            WAIT_TIMEOUT_VAL => Err(Error::os("wait for a dialer")(
                                io::Error::new(
                                    io::ErrorKind::TimedOut,
                                    "timed out waiting for lane dialer",
                                ),
                            )),
                            _ => Err(Error::os("wait for a dialer")(io::Error::last_os_error())),
                        };
                    }
                    let mut n = 0u32;
                    // SAFETY: as above; the connect has completed.
                    if unsafe { GetOverlappedResult(raw(&pipe), &overlapped, &mut n, 1) } == 0 {
                        return Err(Error::os("accept")(io::Error::last_os_error()));
                    }
                    true
                }
                _ => return Err(Error::os("accept")(error)),
            };
        debug_assert!(ready);
        // The next dialer finds an instance waiting.
        *next = Some(instance(&self.name, false, &self.security).map_err(Error::os("listen"))?);
        Ok(Some(
            LocalStream::new(pipe, Side::Server).map_err(Error::os("accept"))?,
        ))
    }
}

/// Connects to a named pipe at `path`, retrying `ERROR_PIPE_BUSY` with a bounded wait.
pub fn connect(path: &Path) -> Result<LocalStream> {
    let name = pipe_name(&path.to_string_lossy());
    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(2000);
    loop {
        match dial_once(&name) {
            Ok(pipe) => return LocalStream::new(pipe, Side::Client).map_err(Error::io("connect", path)),
            Err(error) if error.raw_os_error() == Some(ERROR_PIPE_BUSY as i32) => {
                let remaining = deadline
                    .saturating_duration_since(std::time::Instant::now())
                    .as_millis()
                    .min(2000) as u32;
                if remaining == 0 {
                    return Err(Error::io("connect", path)(io::Error::new(
                        io::ErrorKind::TimedOut,
                        "timed out waiting for busy named pipe",
                    )));
                }
                // SAFETY: a NUL-terminated pipe name.
                if unsafe { WaitNamedPipeW(name.as_ptr(), remaining) } == 0 {
                    return Err(Error::io("connect", path)(io::Error::last_os_error()));
                }
            }
            Err(error) => return Err(Error::io("connect", path)(error)),
        }
    }
}

/// Two connected ends, on a pipe whose name nobody else knows, its dialer checked to be this
/// process.
pub fn pair() -> Result<(LocalStream, LocalStream)> {
    let mut nonce = [0u8; 16];
    getrandom::fill(&mut nonce)
        .map_err(|e| Error::os("name a pipe")(io::Error::other(e.to_string())))?;
    let name = pipe_name(&hex::encode(nonce));
    let security = Security::user_only().map_err(Error::os("secure a pipe"))?;
    let server = instance(&name, true, &security).map_err(Error::os("pair"))?;
    let client = dial(&name).map_err(Error::os("pair"))?;
    let signal = event().map_err(Error::os("pair"))?;
    let mut overlapped = OVERLAPPED { hEvent: raw(&signal), ..Default::default() };
    // SAFETY: a live pipe instance whose dialer has already connected, and an OVERLAPPED that
    // outlives any wait for it.
    if unsafe { ConnectNamedPipe(raw(&server), &mut overlapped) } == 0 {
        let error = io::Error::last_os_error();
        match error.raw_os_error().map(|code| code as u32) {
            Some(ERROR_PIPE_CONNECTED) => {}
            Some(ERROR_IO_PENDING) => {
                let mut n = 0u32;
                // SAFETY: the connect started above; this waits for it.
                if unsafe { GetOverlappedResult(raw(&server), &overlapped, &mut n, 1) } == 0 {
                    return Err(Error::os("pair")(io::Error::last_os_error()));
                }
            }
            _ => return Err(Error::os("pair")(error)),
        }
    }
    let server = LocalStream::new(server, Side::Server).map_err(Error::os("pair"))?;
    if server.peer_pid().map_err(Error::os("pair"))? != std::process::id() {
        return Err(Error::os("pair")(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "another process dialed a private pipe",
        )));
    }
    let client = LocalStream::new(client, Side::Client).map_err(Error::os("pair"))?;
    Ok((client, server))
}

fn pipe_name(text: &str) -> Vec<u16> {
    let digest = Sha256::digest(text.as_bytes());
    format!(r"\\.\pipe\cozy-{}", hex::encode(&digest[..16]))
        .encode_utf16()
        .chain([0])
        .collect()
}

fn instance(name: &[u16], first: bool, security: &Security) -> io::Result<OwnedHandle> {
    let mode = PIPE_ACCESS_DUPLEX
        | FILE_FLAG_OVERLAPPED
        | if first {
            FILE_FLAG_FIRST_PIPE_INSTANCE
        } else {
            0
        };
    let kind = PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS;
    let attributes = security.attributes();
    // SAFETY: a NUL-terminated name and security attributes that outlive the call.
    let pipe = unsafe {
        CreateNamedPipeW(
            name.as_ptr(),
            mode,
            kind,
            PIPE_UNLIMITED_INSTANCES,
            64 << 10,
            64 << 10,
            0,
            &attributes,
        )
    };
    owned(pipe)
}

fn dial_once(name: &[u16]) -> io::Result<OwnedHandle> {
    // SAFETY: a NUL-terminated name; no template file.
    let pipe = unsafe {
        CreateFileW(
            name.as_ptr(),
            GENERIC_READ | GENERIC_WRITE,
            0,
            ptr::null(),
            OPEN_EXISTING,
            FILE_FLAG_OVERLAPPED | SECURITY_SQOS_PRESENT | SECURITY_IDENTIFICATION,
            ptr::null_mut(),
        )
    };
    owned(pipe)
}

fn dial(name: &[u16]) -> io::Result<OwnedHandle> {
    loop {
        match dial_once(name) {
            Ok(pipe) => return Ok(pipe),
            Err(error) if error.raw_os_error() == Some(ERROR_PIPE_BUSY as i32) => {}
            Err(error) => return Err(error),
        }
        // Every instance is taken: the kernel wakes this when one frees.
        // SAFETY: a NUL-terminated name.
        if unsafe { WaitNamedPipeW(name.as_ptr(), NMPWAIT_WAIT_FOREVER) } == 0 {
            return Err(io::Error::last_os_error());
        }
    }
}

/// Runs one overlapped read or write and waits for it to finish. Given `waits` milliseconds, one
/// not done by then is cancelled and answers `WouldBlock` (0: not done at once) or `TimedOut`.
fn transfer(
    pipe: &OwnedHandle,
    event: &OwnedHandle,
    waits: Option<u32>,
    start: impl FnOnce(*mut OVERLAPPED) -> i32,
) -> io::Result<u32> {
    let mut overlapped = OVERLAPPED { hEvent: raw(event), ..Default::default() };
    if start(&mut overlapped) == 0 {
        let error = io::Error::last_os_error();
        if error.raw_os_error() != Some(ERROR_IO_PENDING as i32) {
            return Err(error);
        }
        if let Some(ms) = waits {
            // SAFETY: a live event the operation signals.
            if unsafe { WaitForSingleObject(raw(event), ms) } == WAIT_OBJECT_0 {
                let mut done = 0u32;
                // SAFETY: the operation has completed.
                return match unsafe { GetOverlappedResult(raw(pipe), &overlapped, &mut done, 1) } {
                    0 => Err(io::Error::last_os_error()),
                    _ => Ok(done),
                };
            }
            // SAFETY: the operation started above on this pipe.
            unsafe { CancelIoEx(raw(pipe), &overlapped) };
            let mut done = 0u32;
            // SAFETY: as above; waits for the cancellation (or completion) to land.
            if unsafe { GetOverlappedResult(raw(pipe), &overlapped, &mut done, 1) } == 0 {
                let error = io::Error::last_os_error();
                return Err(match error.raw_os_error().map(|code| code as u32) {
                    Some(ERROR_OPERATION_ABORTED) if ms == 0 => io::ErrorKind::WouldBlock.into(),
                    Some(ERROR_OPERATION_ABORTED) => io::ErrorKind::TimedOut.into(),
                    _ => error,
                });
            }
            return Ok(done);
        }
    }
    let mut done = 0u32;
    // SAFETY: the operation started above on this pipe; this waits for it.
    match unsafe { GetOverlappedResult(raw(pipe), &overlapped, &mut done, 1) } {
        0 => Err(io::Error::last_os_error()),
        _ => Ok(done),
    }
}

fn ended(error: &io::Error) -> bool {
    matches!(
        error.raw_os_error().map(|code| code as u32),
        Some(ERROR_BROKEN_PIPE | ERROR_PIPE_NOT_CONNECTED)
    )
}

/// A manual-reset event, unsignaled.
fn event() -> io::Result<OwnedHandle> {
    // SAFETY: no attributes and no name.
    owned(unsafe { CreateEventW(ptr::null(), 1, 0, ptr::null()) })
}

pub(crate) fn open_process(pid: u32, access: u32) -> io::Result<OwnedHandle> {
    // SAFETY: a plain call; a null handle is the failure.
    owned(unsafe { OpenProcess(access, 0, pid) })
}

fn owned(handle: HANDLE) -> io::Result<OwnedHandle> {
    if handle.is_null() || handle == INVALID_HANDLE_VALUE {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: a new handle that is now ours.
    Ok(unsafe { OwnedHandle::from_raw_handle(handle) })
}

fn raw(handle: &OwnedHandle) -> HANDLE {
    handle.as_raw_handle()
}

/// A security descriptor whose only ACE gives this user every right: no other user, and no
/// service, may open the pipe.
struct Security(PSECURITY_DESCRIPTOR);

// SAFETY: a LocalAlloc'd descriptor, only read after it is made.
unsafe impl Send for Security {}
// SAFETY: as above.
unsafe impl Sync for Security {}

impl Security {
    fn user_only() -> io::Result<Self> {
        let sid = this_user()?;
        let sddl: Vec<u16> = format!("D:P(A;;GA;;;{sid})")
            .encode_utf16()
            .chain([0])
            .collect();
        let mut descriptor: PSECURITY_DESCRIPTOR = ptr::null_mut();
        // SAFETY: a NUL-terminated SDDL string and a writable descriptor pointer.
        if unsafe {
            ConvertStringSecurityDescriptorToSecurityDescriptorW(
                sddl.as_ptr(),
                SDDL_REVISION_1,
                &mut descriptor,
                ptr::null_mut(),
            )
        } == 0
        {
            return Err(io::Error::last_os_error());
        }
        Ok(Self(descriptor))
    }

    fn attributes(&self) -> SECURITY_ATTRIBUTES {
        SECURITY_ATTRIBUTES {
            nLength: mem::size_of::<SECURITY_ATTRIBUTES>() as u32,
            lpSecurityDescriptor: self.0,
            bInheritHandle: 0,
        }
    }
}

impl Drop for Security {
    fn drop(&mut self) {
        // SAFETY: the descriptor the conversion allocated, freed once.
        unsafe { LocalFree(self.0 as HLOCAL) };
    }
}

/// The user this process runs as, as an SID string; read once.
pub(crate) fn this_user() -> io::Result<String> {
    static USER: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    if let Some(user) = USER.get() {
        return Ok(user.clone());
    }
    // SAFETY: this process's pseudo-handle, valid for the call.
    let user = token_user(unsafe { GetCurrentProcess() })?;
    Ok(USER.get_or_init(|| user).clone())
}

/// The user `process` runs as, as an SID string, from its token.
pub(crate) fn token_user(process: HANDLE) -> io::Result<String> {
    let mut token: HANDLE = ptr::null_mut();
    // SAFETY: a live process handle and a writable token handle.
    if unsafe { OpenProcessToken(process, TOKEN_QUERY, &mut token) } == 0 {
        return Err(io::Error::last_os_error());
    }
    let token = owned(token)?;
    let mut size = 0u32;
    // SAFETY: a size query: no buffer.
    unsafe { GetTokenInformation(raw(&token), TokenUser, ptr::null_mut(), 0, &mut size) };
    let mut buffer = vec![0u64; (size as usize).div_ceil(8)];
    // SAFETY: a buffer of at least `size` bytes, aligned for TOKEN_USER.
    if unsafe {
        GetTokenInformation(
            raw(&token),
            TokenUser,
            buffer.as_mut_ptr().cast(),
            size,
            &mut size,
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: the call filled a TOKEN_USER at the buffer's start.
    let user = unsafe { &*(buffer.as_ptr() as *const TOKEN_USER) };
    let mut text: *mut u16 = ptr::null_mut();
    // SAFETY: the SID the token names and a writable string pointer.
    if unsafe { ConvertSidToStringSidW(user.User.Sid, &mut text) } == 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: a NUL-terminated string the conversion allocated.
    let sid = unsafe {
        let len = (0..).take_while(|&i| *text.add(i) != 0).count();
        String::from_utf16_lossy(std::slice::from_raw_parts(text, len))
    };
    // SAFETY: the string the conversion allocated, freed once.
    unsafe { LocalFree(text as HLOCAL) };
    Ok(sid)
}

/// Duplicates `handle` into the process at the other end of `stream`, through the process
/// handle the stream keeps (never a pid looked up now); the value it has there.
pub(crate) fn duplicate_into_peer(stream: &LocalStream, handle: RawHandle) -> io::Result<u64> {
    stream.peer_accepts_handles()?;
    let process = stream.peer_process()?;
    let mut target: HANDLE = ptr::null_mut();
    // SAFETY: live source and target processes, a live handle and a writable target.
    if unsafe {
        DuplicateHandle(
            GetCurrentProcess(),
            handle,
            process.as_raw_handle(),
            &mut target,
            0,
            0,
            DUPLICATE_SAME_ACCESS,
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    Ok(target as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::{Command, Stdio};

    #[test]
    fn disconnected_client_before_accept_is_not_a_listener_failure() {
        let root = tempfile::tempdir().unwrap();
        let listener = LocalListener::bind(&root.path().join("pipe")).unwrap();
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "ipc::windows::tests::connect_then_exit_fixture",
                "--nocapture",
            ])
            .env("COZY_PIPE_CLOSE_TEST", root.path())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit())
            .spawn()
            .unwrap();
        while !root.path().join("connected").exists() {
            assert!(
                child.try_wait().unwrap().is_none(),
                "pipe fixture exited before connecting"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let exact = Exact::open(&crate::process::Birth::of(child.id()).unwrap())
            .unwrap()
            .unwrap();
        std::fs::write(root.path().join("release"), []).unwrap();
        assert!(child.wait().unwrap().success());
        assert!(listener.accept_unless(&exact).unwrap().is_none());
    }

    #[test]
    fn connect_then_exit_fixture() {
        let Some(root) = std::env::var_os("COZY_PIPE_CLOSE_TEST").map(std::path::PathBuf::from)
        else {
            return;
        };
        let stream = LocalStream::connect(&root.join("pipe")).unwrap();
        std::fs::write(root.join("connected"), []).unwrap();
        while !root.join("release").exists() {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        drop(stream);
    }
}
