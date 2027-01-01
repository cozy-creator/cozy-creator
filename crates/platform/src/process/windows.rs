//! Windows: births from creation times, exact handles as process HANDLEs (an open handle keeps the
//! PID from being reused), trees as Job Objects.
#![allow(unsafe_code)]
use super::{Birth, State};
use std::{
    ffi::OsString,
    fs::File,
    io, iter, mem,
    os::windows::{
        io::{AsRawHandle, FromRawHandle, OwnedHandle},
        process::{CommandExt, ExitStatusExt},
    },
    path::Path,
    process::{Child, Command, ExitStatus},
    ptr,
    time::Duration,
};
use windows_sys::Win32::{
    Foundation::{
        CloseHandle, ERROR_ACCESS_DENIED, ERROR_INVALID_PARAMETER,
        FILETIME, HANDLE, HANDLE_FLAG_INHERIT, INVALID_HANDLE_VALUE, SetHandleInformation, WAIT_OBJECT_0,
        WAIT_TIMEOUT,
    },
    System::{
        Diagnostics::ToolHelp::{
            CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
        },
        JobObjects::{
            AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
            SetInformationJobObject, TerminateJobObject,
        },
        Threading::{
            CREATE_BREAKAWAY_FROM_JOB, CREATE_NEW_PROCESS_GROUP, CREATE_NO_WINDOW,
            CREATE_SUSPENDED, CREATE_UNICODE_ENVIRONMENT, CreateProcessW, DETACHED_PROCESS,
            DeleteProcThreadAttributeList, EXTENDED_STARTUPINFO_PRESENT, GetCurrentProcess,
            GetExitCodeProcess, GetProcessIoCounters, GetProcessTimes, INFINITE, IO_COUNTERS,
            InitializeProcThreadAttributeList, OpenProcess, OpenProcessToken, OpenThread,
            PROC_THREAD_ATTRIBUTE_HANDLE_LIST, PROCESS_INFORMATION,
            PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_SYNCHRONIZE, PROCESS_TERMINATE,
            ResumeThread, STARTF_USESTDHANDLES, STARTUPINFOEXW, THREAD_SUSPEND_RESUME,
            TerminateProcess, UpdateProcThreadAttribute, WaitForSingleObject,
        },
    },
};

/// A DLL asked for by its name alone comes from `dir` before Windows' own folders and `PATH`.
pub fn dll_directory(dir: &Path) -> io::Result<()> {
    let wide: Vec<u16> = std::os::windows::ffi::OsStrExt::encode_wide(dir.as_os_str()).chain([0]).collect();
    // SAFETY: `wide` ends in a zero and outlives the call, which copies it.
    match unsafe { windows_sys::Win32::System::LibraryLoader::SetDllDirectoryW(wide.as_ptr()) } {
        0 => Err(io::Error::last_os_error()),
        _ => Ok(()),
    }
}

#[derive(Debug)]
pub(super) struct Handle(pub(super) OwnedHandle);

/// The tree's job.
#[derive(Debug)]
pub(super) struct Group(OwnedHandle);

pub(super) fn birth(pid: u32) -> io::Result<Birth> {
    let process = open_process(pid, PROCESS_QUERY_LIMITED_INFORMATION)?;
    Ok(Birth {
        pid,
        boot_id: String::new(),
        start_ticks: created(&process)?,
    })
}

pub(super) fn state(birth: &Birth) -> io::Result<State> {
    let process = match open_process(
        birth.pid,
        PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_SYNCHRONIZE,
    ) {
        Ok(process) => process,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(State::Gone),
        Err(error) => return Err(error),
    };
    if created(&process)? != birth.start_ticks || signaled(&process, Some(Duration::ZERO))? {
        return Ok(State::Gone);
    }
    Ok(State::Live)
}

/// An exited process is refused: Windows has no reaping, and any process (a console host) may keep
/// a dead one's object alive with a handle.
pub(super) fn open(birth: &Birth) -> io::Result<Option<Handle>> {
    let access = PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_SYNCHRONIZE | PROCESS_TERMINATE;
    match open_process(birth.pid, access) {
        Ok(process)
            if created(&process)? == birth.start_ticks
                && !signaled(&process, Some(Duration::ZERO))? =>
        {
            Ok(Some(Handle(process)))
        }
        Ok(_) => Ok(None),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error),
    }
}

pub(super) fn kill(handle: &Handle, _: &Birth) -> io::Result<()> {
    // SAFETY: a live process handle opened with PROCESS_TERMINATE.
    if unsafe { TerminateProcess(raw(&handle.0), 1) } == 0 {
        let error = io::Error::last_os_error();
        // Terminating a process that already exited is refused; it is done.
        if !signaled(&handle.0, Some(Duration::ZERO))? {
            return Err(error);
        }
    }
    Ok(())
}

pub(super) fn executable(handle: &Handle) -> io::Result<std::path::PathBuf> {
    use std::os::windows::ffi::OsStringExt;
    use windows_sys::Win32::System::Threading::QueryFullProcessImageNameW;
    let mut buffer = vec![0u16; 32768];
    let mut length = buffer.len() as u32;
    // SAFETY: an exact process handle with query rights and a buffer of the declared size.
    if unsafe { QueryFullProcessImageNameW(raw(&handle.0), 0, buffer.as_mut_ptr(), &mut length) }
        == 0
    {
        return Err(io::Error::last_os_error());
    }
    Ok(std::ffi::OsString::from_wide(&buffer[..length as usize]).into())
}

pub(super) fn background_thread() {}

pub(super) fn background_process() {
    use windows_sys::Win32::System::Threading::{BELOW_NORMAL_PRIORITY_CLASS, GetCurrentProcess, SetPriorityClass};
    // SAFETY: the pseudo-handle of this process, always valid. Processes it starts inherit the class.
    unsafe { SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS) };
}

pub(super) fn set_name(_: &str) -> crate::Result<()> {
    Err(crate::Error::unsupported(crate::Seam::Process))
}

/// Every live process descended from `leader`: Windows has no process groups, but every process
/// names its parent, an orphan its exited one too. A child is born after its parent, and before
/// any later process that took the parent's id once it exited.
pub(super) fn group_members(leader: &Birth) -> Vec<Birth> {
    let parents = parents();
    let (mut members, mut frontier) = (Vec::<Birth>::new(), vec![leader.clone()]);
    while let Some(parent) = frontier.pop() {
        let reused = birth(parent.pid).ok().filter(|now| now.start_ticks != parent.start_ticks).map(|now| now.start_ticks);
        for &(pid, _) in parents.iter().filter(|(pid, of)| *of == parent.pid && *pid != leader.pid) {
            let Ok(child) = birth(pid) else { continue };
            let ours = child.start_ticks >= parent.start_ticks && reused.is_none_or(|taken| child.start_ticks < taken);
            if ours && !members.iter().any(|m| m.pid == pid) {
                frontier.push(child.clone());
                members.push(child);
            }
        }
    }
    members
}

/// Kernel plus user time in nanoseconds, and every byte the process read, wrote or otherwise moved:
/// Windows' I/O counters count files, sockets and devices alike (a download is progress).
pub(super) fn meter(pid: u32) -> Option<(u64, u64)> {
    let process = open_process(pid, PROCESS_QUERY_LIMITED_INFORMATION).ok()?;
    let [_, _, kernel, user] = times(raw(&process)).ok()?;
    let io = counters(&process)?;
    let moved = io.ReadTransferCount.saturating_add(io.WriteTransferCount).saturating_add(io.OtherTransferCount);
    Some((ticks(kernel).saturating_add(ticks(user)).saturating_mul(100), moved))
}

/// Bytes written: files, sockets and devices.
pub(super) fn written_bytes(pid: u32) -> Option<u64> {
    let process = open_process(pid, PROCESS_QUERY_LIMITED_INFORMATION).ok()?;
    Some(counters(&process)?.WriteTransferCount)
}

fn counters(process: &OwnedHandle) -> Option<IO_COUNTERS> {
    let mut io = IO_COUNTERS::default();
    // SAFETY: a live handle with query access and a record the call fills.
    (unsafe { GetProcessIoCounters(raw(process), &mut io) } != 0).then_some(io)
}

pub(super) fn become_subreaper() -> crate::Result<()> {
    Err(crate::Error::unsupported(crate::Seam::Process))
}

/// A job ends its members with its last handle, this process's end included.
#[cfg(feature = "seams-core")]
pub(super) fn spawn_tied(command: &mut std::process::Command) -> io::Result<(std::process::Child, crate::contain::Scope)> {
    let scope = crate::contain::Scope::create("").map_err(io::Error::other)?;
    let mut child = command.spawn()?;
    if let Err(error) = scope.adopt(child.id()) {
        // Over already, it needs none.
        if child.try_wait()?.is_none() {
            let _ = child.kill();
            return Err(io::Error::other(error));
        }
    }
    Ok((child, scope))
}

pub(super) fn die_with_parent(_: u32) -> crate::Result<bool> {
    Err(crate::Error::unsupported(crate::Seam::Process))
}

/// A process id that names no process any more.
pub(super) fn gone(error: &io::Error) -> bool {
    error.raw_os_error() == Some(ERROR_INVALID_PARAMETER as i32)
}

pub(super) fn wait(handle: &Handle, period: Option<Duration>) -> io::Result<bool> {
    signaled(&handle.0, period)
}

pub(super) fn spawn(command: &mut Command) -> io::Result<(Child, Group)> {
    let job = job()?;
    command.creation_flags(CREATE_SUSPENDED | CREATE_NEW_PROCESS_GROUP);
    let mut child = command.spawn()?;
    // Fails closed: a child the job cannot take is ended before it ran one instruction.
    // SAFETY: a live job and a live, suspended process.
    let adopted = match unsafe { AssignProcessToJobObject(raw(&job), child.as_raw_handle()) } {
        0 => Err(io::Error::last_os_error()),
        _ => resume(child.id()),
    };
    if let Err(error) = adopted {
        let _ = child.kill();
        let _ = child.wait();
        return Err(error);
    }
    Ok((child, Group(job)))
}

pub(super) fn kill_group(group: &Group, _: &Child) -> io::Result<()> {
    // SAFETY: a live job handle.
    match unsafe { TerminateJobObject(raw(&group.0), 1) } {
        0 => Err(io::Error::last_os_error()),
        _ => Ok(()),
    }
}

/// The tree's job ends every member when its last handle closes, the spawner's death included.
pub(crate) fn job() -> io::Result<OwnedHandle> {
    // SAFETY: default security, unnamed.
    let job = owned(unsafe { CreateJobObjectW(ptr::null(), ptr::null()) })?;
    let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    // SAFETY: a live job and a correctly sized limit structure.
    let set = unsafe {
        SetInformationJobObject(
            raw(&job),
            JobObjectExtendedLimitInformation,
            (&limits as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
            mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        )
    };
    if set == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(job)
}

#[derive(Debug)]
pub(super) struct Detached {
    process: OwnedHandle,
    pid: u32,
}

impl Detached {
    pub(super) fn pid(&self) -> u32 {
        self.pid
    }

    pub(super) fn try_wait(&mut self) -> io::Result<Option<ExitStatus>> {
        if !signaled(&self.process, Some(Duration::ZERO))? {
            return Ok(None);
        }
        let mut code = 0;
        // SAFETY: a live process handle and a writable exit code.
        if unsafe { GetExitCodeProcess(raw(&self.process), &mut code) } == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(Some(ExitStatus::from_raw(code)))
    }

    pub(super) fn wait(&mut self) -> io::Result<ExitStatus> {
        signaled(&self.process, None)?;
        self.try_wait()?.ok_or_else(|| io::Error::other("the process has not exited"))
    }
}

/// [`super::spawn_detached_piped`] on Windows: no console window, own process group, and
/// breakaway from the spawner's job when permitted, preserving caller-configured stdio pipes.
pub(super) fn spawn_detached_piped(command: &mut Command) -> io::Result<Child> {
    let base = CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP;
    command.creation_flags(base | CREATE_BREAKAWAY_FROM_JOB);
    match command.spawn() {
        Ok(child) => Ok(child),
        Err(error) if error.raw_os_error() == Some(ERROR_ACCESS_DENIED as i32) => {
            command.creation_flags(base);
            command.spawn()
        }
        Err(error) => Err(error),
    }
}

pub(super) fn block_session_signals() -> io::Result<()> {
    Ok(())
}

struct SessionExitState {
    signaled: bool,
    done: bool,
}

static SESSION_EXIT: std::sync::OnceLock<(
    std::sync::Mutex<SessionExitState>,
    std::sync::Condvar,
)> = std::sync::OnceLock::new();

pub(super) struct SessionExitGuard;

impl Drop for SessionExitGuard {
    fn drop(&mut self) {
        if let Some((lock, cv)) = SESSION_EXIT.get() {
            let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
            state.done = true;
            cv.notify_all();
        }
    }
}

pub(super) fn wait_session_exit() -> io::Result<SessionExitGuard> {
    use windows_sys::Win32::System::Console::{
        CTRL_LOGOFF_EVENT, CTRL_SHUTDOWN_EVENT, SetConsoleCtrlHandler,
    };

    let gate = SESSION_EXIT.get_or_init(|| {
        (
            std::sync::Mutex::new(SessionExitState {
                signaled: false,
                done: false,
            }),
            std::sync::Condvar::new(),
        )
    });

    unsafe extern "system" fn handler(ctrl_type: u32) -> i32 {
        if ctrl_type == CTRL_LOGOFF_EVENT || ctrl_type == CTRL_SHUTDOWN_EVENT {
            if let Some((lock, cv)) = SESSION_EXIT.get() {
                let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
                state.signaled = true;
                cv.notify_all();
                // Keep the control handler alive up to 4 s while the supervisor unmounts, seals
                // its view guard, and removes its socket/record so csrss.exe doesn't kill us early.
                let deadline = std::time::Instant::now() + Duration::from_secs(4);
                while !state.done {
                    let remaining = deadline.saturating_duration_since(std::time::Instant::now());
                    if remaining.is_zero() {
                        break;
                    }
                    let (next, _) = cv
                        .wait_timeout(state, remaining)
                        .unwrap_or_else(|e| e.into_inner());
                    state = next;
                }
            }
            return 1;
        }
        0
    }

    // SAFETY: `handler` is a static `PHANDLER_ROUTINE` callback registered with Windows.
    if unsafe { SetConsoleCtrlHandler(Some(handler), 1) } == 0 {
        return Err(io::Error::last_os_error());
    }
    let (lock, cv) = gate;
    let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
    while !state.signaled {
        state = cv.wait(state).unwrap_or_else(|e| e.into_inner());
    }
    Ok(SessionExitGuard)
}

/// Reads the user's clean Windows login environment block (`CreateEnvironmentBlock(..., FALSE)`),
/// matching what the HKCU `Run` key receives at logon without inheriting the current shell.
pub(super) fn login_environment() -> Option<std::collections::BTreeMap<String, String>> {
    use std::ffi::c_void;
    use windows_sys::Win32::Security::{TOKEN_DUPLICATE, TOKEN_QUERY};
    #[link(name = "userenv")]
    unsafe extern "system" {
        fn CreateEnvironmentBlock(
            lp_environment: *mut *mut c_void,
            h_token: HANDLE,
            b_inherit: i32,
        ) -> i32;
        fn DestroyEnvironmentBlock(lp_environment: *mut c_void) -> i32;
    }
    let mut token: HANDLE = ptr::null_mut();
    // SAFETY: current process pseudo-handle and writable token pointer.
    if unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY | TOKEN_DUPLICATE, &mut token) }
        == 0
    {
        return None;
    }
    // SAFETY: fresh token handle returned by OpenProcessToken.
    let token = unsafe { OwnedHandle::from_raw_handle(token) };
    let mut block: *mut c_void = ptr::null_mut();
    // SAFETY: live token handle with TOKEN_QUERY|TOKEN_DUPLICATE; bInherit = 0 prevents shell inheritance.
    if unsafe { CreateEnvironmentBlock(&mut block, raw(&token), 0) } == 0 || block.is_null() {
        return None;
    }
    let mut env = std::collections::BTreeMap::new();
    // SAFETY: CreateEnvironmentBlock returns a double-NUL-terminated UTF-16 sequence valid until DestroyEnvironmentBlock.
    unsafe {
        let mut cursor = block as *const u16;
        while *cursor != 0 {
            let mut len = 0usize;
            while *cursor.add(len) != 0 {
                len += 1;
            }
            let slice = std::slice::from_raw_parts(cursor, len);
            let entry = String::from_utf16_lossy(slice);
            if let Some((k, v)) = entry.split_once('=') {
                if !k.is_empty() {
                    env.insert(k.to_owned(), v.to_owned());
                }
            }
            cursor = cursor.add(len + 1);
        }
        DestroyEnvironmentBlock(block);
    }
    Some(env)
}

fn encode_env_block(env: &std::collections::BTreeMap<String, String>) -> Vec<u16> {
    // Windows requires the environment block to be sorted case-insensitively by key.
    let mut pairs: Vec<(&str, &str)> = env.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    pairs.sort_by(|(a, _), (b, _)| a.to_ascii_uppercase().cmp(&b.to_ascii_uppercase()));
    let mut block = Vec::new();
    for (k, v) in pairs {
        block.extend(k.encode_utf16());
        block.push(b'=' as u16);
        block.extend(v.encode_utf16());
        block.push(0);
    }
    if block.is_empty() {
        block.push(0);
    }
    block.push(0);
    block
}

/// std's spawn hands a child every inheritable handle this process holds, a pipe its caller reads
/// to the end among them (`out=$(cozy status)`): a child that outlives this process would hold that
/// end open forever. So CreateProcessW here, with a handle list of exactly the child's own.
pub(super) fn detach(
    program: &Path,
    args: &[OsString],
    log: Option<File>,
    dir: &Path,
    environment: Option<&std::collections::BTreeMap<String, String>>,
) -> io::Result<Detached> {
    let null = File::options().read(true).write(true).open("NUL")?;
    let out = log.as_ref().unwrap_or(&null);
    let mut handles = vec![null.as_raw_handle(), out.as_raw_handle()];
    handles.dedup();
    for &handle in &handles {
        // SAFETY: handles this function owns, closed once the child has its own.
        if unsafe { SetHandleInformation(handle, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT) } == 0 {
            return Err(io::Error::last_os_error());
        }
    }
    let attributes = Attributes::handles(&handles)?;
    let mut info = STARTUPINFOEXW::default();
    info.StartupInfo.cb = mem::size_of::<STARTUPINFOEXW>() as u32;
    info.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    info.StartupInfo.hStdInput = null.as_raw_handle();
    info.StartupInfo.hStdOutput = out.as_raw_handle();
    info.StartupInfo.hStdError = out.as_raw_handle();
    info.lpAttributeList = attributes.0.as_ptr().cast_mut().cast();
    let mut line: Vec<u16> = command_line(program, args)
        .encode_utf16()
        .chain(iter::once(0))
        .collect();
    let dir: Vec<u16> = std::os::windows::ffi::OsStrExt::encode_wide(dir.as_os_str())
        .chain(iter::once(0))
        .collect();
    let env_block = environment.map(encode_env_block);
    let env_ptr = env_block
        .as_ref()
        .map_or(ptr::null(), |block| block.as_ptr().cast());
    let mut flags = CREATE_NEW_PROCESS_GROUP
        | DETACHED_PROCESS
        | CREATE_BREAKAWAY_FROM_JOB
        | EXTENDED_STARTUPINFO_PRESENT;
    if env_block.is_some() {
        flags |= CREATE_UNICODE_ENVIRONMENT;
    }
    loop {
        let mut process = PROCESS_INFORMATION::default();
        // SAFETY: a writable, nul-terminated command line and a nul-terminated directory; the
        // startup information, its attribute list, and optional UTF-16 environment block outlive the call.
        let created = unsafe {
            CreateProcessW(
                ptr::null(),
                line.as_mut_ptr(),
                ptr::null(),
                ptr::null(),
                1,
                flags,
                env_ptr,
                dir.as_ptr(),
                &info.StartupInfo,
                &mut process,
            )
        };
        if created != 0 {
            // SAFETY: the new thread's handle, not needed; the process's is now ours.
            unsafe { CloseHandle(process.hThread) };
            return Ok(Detached {
                // SAFETY: CreateProcessW succeeded, so this is a live handle that only this
                // function holds, and nothing else closes it.
                process: unsafe { OwnedHandle::from_raw_handle(process.hProcess) },
                pid: process.dwProcessId,
            });
        }
        let error = io::Error::last_os_error();
        // The spawner's job forbids breakaway: the child stays inside it.
        if flags & CREATE_BREAKAWAY_FROM_JOB != 0
            && error.raw_os_error() == Some(ERROR_ACCESS_DENIED as i32)
        {
            flags &= !CREATE_BREAKAWAY_FROM_JOB;
            continue;
        }
        return Err(error);
    }
}

/// A PROC_THREAD_ATTRIBUTE_LIST holding one handle list, which must outlive it.
struct Attributes(Vec<usize>);

impl Attributes {
    fn handles(handles: &[HANDLE]) -> io::Result<Self> {
        let mut size = 0;
        // SAFETY: asks only for the size one attribute needs; fails with that size.
        unsafe { InitializeProcThreadAttributeList(ptr::null_mut(), 1, 0, &mut size) };
        let mut list = Attributes(vec![0; size.div_ceil(mem::size_of::<usize>())]);
        let start = list.0.as_mut_ptr().cast();
        // SAFETY: a pointer-aligned buffer of the size asked for.
        if unsafe { InitializeProcThreadAttributeList(start, 1, 0, &mut size) } == 0 {
            list.0 = Vec::new();
            return Err(io::Error::last_os_error());
        }
        // SAFETY: an initialized list and a handle array that outlives it.
        let updated = unsafe {
            UpdateProcThreadAttribute(
                start,
                0,
                PROC_THREAD_ATTRIBUTE_HANDLE_LIST as usize,
                handles.as_ptr().cast(),
                mem::size_of_val(handles),
                ptr::null_mut(),
                ptr::null(),
            )
        };
        if updated == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(list)
    }
}

impl Drop for Attributes {
    fn drop(&mut self) {
        if !self.0.is_empty() {
            // SAFETY: a list InitializeProcThreadAttributeList initialized.
            unsafe { DeleteProcThreadAttributeList(self.0.as_mut_ptr().cast()) };
        }
    }
}

/// The program and its arguments as one command line, which `CommandLineToArgvW` splits back.
pub(crate) fn command_line(program: &Path, args: &[OsString]) -> String {
    iter::once(program.as_os_str())
        .chain(args.iter().map(|arg| arg.as_os_str()))
        .map(|word| quote(&word.to_string_lossy()))
        .collect::<Vec<_>>()
        .join(" ")
}

/// One argument as `CommandLineToArgvW` reads it back: quoted when it must be, a quote escaped,
/// and the backslashes before a quote doubled.
fn quote(word: &str) -> String {
    if !word.is_empty() && !word.contains([' ', '\t', '"']) {
        return word.into();
    }
    let mut quoted = String::from('"');
    let mut backslashes = 0;
    for c in word.chars() {
        match c {
            '\\' => backslashes += 1,
            '"' => {
                quoted.extend(iter::repeat_n('\\', backslashes * 2 + 1));
                quoted.push('"');
                backslashes = 0;
            }
            _ => {
                quoted.extend(iter::repeat_n('\\', backslashes));
                quoted.push(c);
                backslashes = 0;
            }
        }
    }
    quoted.extend(iter::repeat_n('\\', backslashes * 2));
    quoted.push('"');
    quoted
}

/// Resumes the one thread of a child created suspended (std keeps no thread handle).
fn resume(pid: u32) -> io::Result<()> {
    // SAFETY: a snapshot of every thread on the system.
    let snapshot = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0) };
    if snapshot == INVALID_HANDLE_VALUE {
        return Err(io::Error::last_os_error());
    }
    let snapshot = owned(snapshot)?;
    let mut entry = THREADENTRY32 {
        dwSize: mem::size_of::<THREADENTRY32>() as u32,
        ..THREADENTRY32::default()
    };
    let mut resumed = 0;
    // SAFETY: a live snapshot and an entry whose size field is set.
    let mut more = unsafe { Thread32First(raw(&snapshot), &mut entry) } != 0;
    while more {
        if entry.th32OwnerProcessID == pid {
            // SAFETY: a thread id the snapshot just listed.
            let thread =
                owned(unsafe { OpenThread(THREAD_SUSPEND_RESUME, 0, entry.th32ThreadID) })?;
            // SAFETY: a live thread handle opened for resuming.
            if unsafe { ResumeThread(raw(&thread)) } == u32::MAX {
                return Err(io::Error::last_os_error());
            }
            resumed += 1;
        }
        // SAFETY: as above.
        more = unsafe { Thread32Next(raw(&snapshot), &mut entry) } != 0;
    }
    match resumed {
        0 => Err(io::Error::other(
            "the suspended child has no thread to resume",
        )),
        _ => Ok(()),
    }
}

pub(super) fn in_kernel(_pid: u32) -> Option<String> {
    None
}

pub(super) fn threads(_pid: u32) -> Vec<super::Thread> {
    vec![]
}

pub(super) fn current_tid() -> u32 {
    0
}

pub(super) fn thread_meter(_pid: u32, _tid: u32) -> Option<(u64, u64)> {
    None
}

pub(super) fn thread_info(_pid: u32, _tid: u32) -> Option<super::Thread> {
    None
}

/// The kernel's boot time in seconds (100 ns ticks since 1601), which a clock step can move:
/// then this boot reads as an earlier one, the safe side.
pub(super) fn boot_id() -> io::Result<String> {
    use windows_sys::Wdk::System::SystemInformation::{
        NtQuerySystemInformation, SystemTimeOfDayInformation,
    };
    // SYSTEM_TIMEOFDAY_INFORMATION: BootTime first, 48 bytes in all.
    let mut info = [0i64; 6];
    // SAFETY: a writable buffer of the size passed.
    let status = unsafe {
        NtQuerySystemInformation(
            SystemTimeOfDayInformation,
            info.as_mut_ptr().cast(),
            48,
            ptr::null_mut(),
        )
    };
    if status < 0 {
        return Err(io::Error::other(format!(
            "NtQuerySystemInformation: {status:#x}"
        )));
    }
    Ok(format!("{}", info[0] / 10_000_000))
}

pub(super) fn parent_of(pid: u32) -> io::Result<u32> {
    parents()
        .into_iter()
        .find(|(child, _)| *child == pid)
        .map(|(_, parent)| parent)
        .ok_or_else(|| io::ErrorKind::NotFound.into())
}

/// Every process with its parent, from one Toolhelp snapshot.
pub(super) fn parents() -> Vec<(u32, u32)> {
    snapshot().unwrap_or_default()
}

fn snapshot() -> io::Result<Vec<(u32, u32)>> {
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        PROCESSENTRY32W, Process32FirstW, Process32NextW, TH32CS_SNAPPROCESS,
    };
    // SAFETY: a snapshot of every process; the handle is owned at once.
    let snapshot = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) };
    if snapshot == INVALID_HANDLE_VALUE {
        return Err(io::Error::last_os_error());
    }
    let snapshot = owned(snapshot)?;
    let mut entry = PROCESSENTRY32W { dwSize: mem::size_of::<PROCESSENTRY32W>() as u32, ..Default::default() };
    // SAFETY: a live snapshot and an entry sized above.
    let mut more = unsafe { Process32FirstW(raw(&snapshot), &mut entry) } != 0;
    let mut table = vec![];
    while more {
        table.push((entry.th32ProcessID, entry.th32ParentProcessID));
        // SAFETY: as above.
        more = unsafe { Process32NextW(raw(&snapshot), &mut entry) } != 0;
    }
    Ok(table)
}

fn open_process(pid: u32, access: u32) -> io::Result<OwnedHandle> {
    // SAFETY: plain call; a null handle is the failure.
    let process = unsafe { OpenProcess(access, 0, pid) };
    if process.is_null() {
        let error = io::Error::last_os_error();
        // No process has this id (any more).
        if error.raw_os_error() == Some(ERROR_INVALID_PARAMETER as i32) {
            return Err(io::ErrorKind::NotFound.into());
        }
        return Err(error);
    }
    // SAFETY: a new handle that is now ours.
    Ok(unsafe { OwnedHandle::from_raw_handle(process) })
}

fn created(process: &OwnedHandle) -> io::Result<u64> {
    Ok(ticks(times(raw(process))?[0]))
}

/// Creation, exit, kernel and user times.
fn times(process: HANDLE) -> io::Result<[FILETIME; 4]> {
    let mut times = [FILETIME::default(); 4];
    let [creation, exit, kernel, user] = &mut times;
    // SAFETY: a live handle with query rights and four writable FILETIMEs.
    if unsafe { GetProcessTimes(process, creation, exit, kernel, user) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(times)
}

fn ticks(time: FILETIME) -> u64 {
    u64::from(time.dwHighDateTime) << 32 | u64::from(time.dwLowDateTime)
}

fn signaled(handle: &OwnedHandle, period: Option<Duration>) -> io::Result<bool> {
    let milliseconds = period.map_or(INFINITE, |period| {
        period.as_millis().min(u128::from(INFINITE - 1)) as u32
    });
    // SAFETY: a live handle with SYNCHRONIZE.
    match unsafe { WaitForSingleObject(raw(handle), milliseconds) } {
        WAIT_OBJECT_0 => Ok(true),
        WAIT_TIMEOUT => Ok(false),
        _ => Err(io::Error::last_os_error()),
    }
}

fn owned(handle: HANDLE) -> io::Result<OwnedHandle> {
    if handle.is_null() {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: a new handle that is now ours.
    Ok(unsafe { OwnedHandle::from_raw_handle(handle) })
}

fn raw(handle: &OwnedHandle) -> HANDLE {
    handle.as_raw_handle()
}
