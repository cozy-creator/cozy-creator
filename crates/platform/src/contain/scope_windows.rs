//! Windows: an executor's scope is a Job Object, which ends every member when it is ended or when
//! its last handle closes, the machine's death included. No scope outlives its machine, so a new
//! machine has none of an earlier one's to sweep.
#![allow(unsafe_code)]
use super::MachineFacts;
use crate::{Error, Result};
use std::{
    collections::BTreeMap,
    io, mem,
    os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle},
    time::{Duration, Instant},
};
use windows_sys::Win32::{
    Foundation::{ERROR_MORE_DATA, WAIT_OBJECT_0},
    System::{
        JobObjects::{
            AssignProcessToJobObject, JOBOBJECT_BASIC_ACCOUNTING_INFORMATION,
            JOBOBJECT_BASIC_PROCESS_ID_LIST, JobObjectBasicAccountingInformation,
            JobObjectBasicProcessIdList, QueryInformationJobObject, TerminateJobObject,
        },
        Threading::{
            OpenProcess, PROCESS_SET_QUOTA, PROCESS_SYNCHRONIZE, PROCESS_TERMINATE,
            WaitForSingleObject,
        },
    },
};

/// Sampling cadence while waiting for terminated job members to exit (resolution, never a deadline).
const SAMPLE: Duration = Duration::from_millis(100);

#[derive(Debug)]
pub struct Scope(OwnedHandle);

impl Scope {
    /// Windows owns the service's descendants through its stable parent's Job Object.
    pub fn inherited(_: &str) -> Result<Self> {
        Err(Error::unsupported(crate::Seam::Containment))
    }

    pub fn create(_: &str) -> Result<Self> {
        Ok(Self(crate::process::job().map_err(Error::os("create a process scope"))?))
    }

    /// None: a scope's members end with its last handle, so none outlives the process that made it (see `sweep`).
    pub fn namespace_processes(_: &str) -> Result<usize> {
        Ok(0)
    }

    pub fn sweep(_: &str) -> Result<usize> {
        Ok(0)
    }

    /// Only Linux tells an OOM kill apart.
    pub fn oom_killed(&self) -> bool {
        false
    }

    pub fn cgroup_relative(&self) -> Option<&str> {
        None
    }

    pub fn environment(&self) -> Option<(&'static str, &str)> {
        None
    }

    /// Live processes in the scope.
    pub fn processes(&self) -> Result<usize> {
        let mut accounting = JOBOBJECT_BASIC_ACCOUNTING_INFORMATION::default();
        self.query(JobObjectBasicAccountingInformation, &mut accounting)
            .map_err(Error::os("count a scope's processes"))?;
        Ok(accounting.ActiveProcesses as usize)
    }

    /// Moves a running process into the scope; its later children start inside it.
    pub fn adopt(&self, pid: u32) -> Result<()> {
        // SAFETY: plain call; a null handle is the failure.
        let process = unsafe { OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, 0, pid) };
        if process.is_null() {
            return Err(Error::os("adopt a process")(io::Error::last_os_error()));
        }
        // SAFETY: a new handle that is now ours.
        let process = unsafe { OwnedHandle::from_raw_handle(process) };
        // SAFETY: a live job and a live process handle with the rights it needs.
        if unsafe { AssignProcessToJobObject(self.0.as_raw_handle(), process.as_raw_handle()) } == 0 {
            return Err(Error::os("adopt a process")(io::Error::last_os_error()));
        }
        Ok(())
    }

    pub(crate) fn kill(&self) -> Result<()> {
        // SAFETY: a live job handle.
        if unsafe { TerminateJobObject(self.0.as_raw_handle(), 1) } == 0 {
            return Err(Error::os("end a process scope")(io::Error::last_os_error()));
        }
        Ok(())
    }

    /// Kill whatever outlived the executor and wait for each to exit. Returns how many processes
    /// were still inside.
    pub fn end(&self) -> Result<usize> {
        let stragglers = self.processes()?;
        if stragglers == 0 {
            return Ok(0);
        }
        // Opened before the kill, so a member's exit is waited on, never a later process's id.
        // Never skip `TerminateJobObject` if listing members fails.
        let mut members: Vec<(u32, OwnedHandle)> = self
            .members()
            .unwrap_or_default()
            .into_iter()
            .filter_map(|pid| open_waitable(pid).map(|h| (pid, h)))
            .collect();
        self.kill()?;
        // Wait while terminated members still release memory/CPU/I/O (design/liveness.md §2 Rule 4,
        // cl-1377): never cut short at an arbitrary 30 s while a CUDA driver unpins host/GPU memory.
        let mut tracker = crate::liveness::Tracker::with_floor(Instant::now(), STALL);
        while !members.is_empty() {
            let mut still_alive = Vec::with_capacity(members.len());
            let mut meters = BTreeMap::new();
            for (pid, handle) in members {
                // SAFETY: a live process handle with SYNCHRONIZE.
                let status = unsafe { WaitForSingleObject(handle.as_raw_handle(), 0) };
                if status == WAIT_OBJECT_0 {
                    continue;
                }
                meters.insert(pid, crate::process::meter(pid));
                still_alive.push((pid, handle));
            }
            members = still_alive;
            if members.is_empty() {
                break;
            }
            let obs = crate::liveness::Observation {
                meters,
                ..Default::default()
            };
            let report = tracker.observe(&obs, Instant::now());
            if report.is_stalled() {
                tracing::warn!(
                    "windows scope still has {} terminated member(s) flat after kill ({}); continuing",
                    members.len(),
                    report.summary()
                );
                break;
            }
            // Wait up to SAMPLE on the first remaining handle before re-checking meters.
            // SAFETY: a live process handle with SYNCHRONIZE.
            unsafe {
                WaitForSingleObject(
                    members[0].1.as_raw_handle(),
                    SAMPLE.as_millis().min(u32::MAX as u128) as u32,
                )
            };
        }
        Ok(stragglers)
    }

    fn members(&self) -> Result<Vec<u32>> {
        let header_bytes = mem::offset_of!(JOBOBJECT_BASIC_PROCESS_ID_LIST, ProcessIdList);
        let mut cap: usize = 256;
        for _ in 0..4 {
            let byte_len = header_bytes + cap * mem::size_of::<usize>();
            let word_len = byte_len.div_ceil(mem::size_of::<usize>());
            let mut buf: Vec<usize> = vec![0usize; word_len];
            let buf_bytes = (word_len * mem::size_of::<usize>()) as u32;
            // SAFETY: `buf` is aligned to `usize` (>= `JOBOBJECT_BASIC_PROCESS_ID_LIST` alignment)
            // and holds at least `buf_bytes` writable bytes.
            let queried = unsafe {
                QueryInformationJobObject(
                    self.0.as_raw_handle(),
                    JobObjectBasicProcessIdList,
                    buf.as_mut_ptr().cast(),
                    buf_bytes,
                    std::ptr::null_mut(),
                )
            };
            let base = buf.as_ptr().cast::<u8>();
            let header = base.cast::<JOBOBJECT_BASIC_PROCESS_ID_LIST>();
            if queried == 0 {
                let error = io::Error::last_os_error();
                if error.raw_os_error() == Some(ERROR_MORE_DATA as i32) {
                    // SAFETY: on ERROR_MORE_DATA, Windows writes the header with the needed count.
                    let assigned =
                        unsafe { std::ptr::addr_of!((*header).NumberOfAssignedProcesses).read() }
                            as usize;
                    cap = assigned.max(cap.saturating_mul(2));
                    continue;
                }
                return Err(Error::os("list a scope's processes")(error));
            }
            // SAFETY: `QueryInformationJobObject` succeeded and populated the header inside `buf`.
            let count =
                unsafe { std::ptr::addr_of!((*header).NumberOfProcessIdsInList).read() } as usize;
            let count = count.min(cap);
            // SAFETY: `header_bytes` is in-bounds of `buf`, aligned to `align_of::<usize>()`, and
            // derived from `base` (`buf.as_ptr()`) so provenance spans the full buffer rather than
            // the 1-element `ProcessIdList` field.
            let list_ptr = unsafe { base.add(header_bytes).cast::<usize>() };
            let mut pids = Vec::with_capacity(count);
            for i in 0..count {
                // SAFETY: `i < count <= cap`, so `list_ptr.add(i)` is in-bounds and `usize`-aligned.
                pids.push(unsafe { list_ptr.add(i).read() } as u32);
            }
            return Ok(pids);
        }
        Err(Error::os("list a scope's processes")(io::Error::from_raw_os_error(
            ERROR_MORE_DATA as i32,
        )))
    }

    fn query<T>(&self, class: i32, into: &mut T) -> io::Result<()> {
        // SAFETY: a live job and a writable record of the class's layout and size.
        let queried = unsafe {
            QueryInformationJobObject(
                self.0.as_raw_handle(),
                class,
                (into as *mut T).cast(),
                mem::size_of::<T>() as u32,
                std::ptr::null_mut(),
            )
        };
        if queried == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
}

fn open_waitable(pid: u32) -> Option<OwnedHandle> {
    // SAFETY: plain call; a null handle is the failure.
    let process = unsafe { OpenProcess(PROCESS_SYNCHRONIZE, 0, pid) };
    // SAFETY: a new handle that is now ours.
    (!process.is_null()).then(|| unsafe { OwnedHandle::from_raw_handle(process) })
}

/// Only Linux tells a member stuck in the kernel apart.
pub fn stuck() -> Vec<super::Stuck> {
    Vec::new()
}

pub fn all_stuck(_: &[crate::process::Birth]) -> bool {
    false
}

pub fn on_stuck(_: impl Fn(&super::Stuck) + Send + Sync + 'static) {}

pub const STALL: std::time::Duration = std::time::Duration::from_secs(60);

/// What a contained machine may use (Linux only).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub struct Budget {
    pub max: u64,
    pub reserve: u64,
    pub used: u64,
}

/// Only Linux contains a machine in a cgroup of its own.
pub fn contain(_: &str) -> std::result::Result<std::path::PathBuf, String> {
    Err("no cgroup v2 on this system".into())
}

pub fn apart(_: &str) -> std::result::Result<std::path::PathBuf, String> {
    Err("no cgroup v2 on this system".into())
}

pub fn stay_in_ram() -> std::result::Result<(), String> {
    Err("no cgroup v2 on this system".into())
}

pub fn may_swap(_: u32) -> Option<bool> {
    None
}

pub fn follow(_: impl FnOnce(&MachineFacts) -> (u64, u64)) -> Option<std::io::Result<Budget>> {
    None
}

pub fn budget() -> Option<Budget> {
    None
}

pub fn pid_in_namespace(_pid: u32, _namespace: &str) -> bool {
    false
}
