//! Windows: the global memory status, and a process's private commit.
#![allow(unsafe_code)]
use super::{HostMemory, ProcessMemory};
use std::{io, mem};
use windows_sys::Win32::{
    Foundation::CloseHandle,
    System::{
        ProcessStatus::{
            K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX,
            PROCESS_MEMORY_COUNTERS_EX2,
        },
        SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX},
        Threading::{OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION},
    },
};

fn status() -> Option<MEMORYSTATUSEX> {
    let mut status = MEMORYSTATUSEX { dwLength: mem::size_of::<MEMORYSTATUSEX>() as u32, ..Default::default() };
    // SAFETY: a writable status of the length given.
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some(status)
}

pub(super) fn total() -> i64 {
    status().map_or(-1, |status| status.ullTotalPhys as i64)
}

/// No limit below physical memory is read here.
/// No swap figures read here: the reserve has no swap term.
pub(super) fn swap() -> (u64, u64) {
    (0, 0)
}

/// No PSI here.
pub(super) fn stall() -> super::Stall {
    super::Stall::default()
}

pub(super) fn limit() -> Option<u64> {
    None
}

pub(super) fn read() -> HostMemory {
    let available = status().map_or(-1, |status| status.ullAvailPhys as i64);
    HostMemory {
        available,
        shmem: 0,
        mem_available: available,
        bound: total(),
        active: 0,
        charged: total() - available,
    }
}

/// What of a process's own memory is in RAM. Its commit wouldn't do: that may count what CUDA has on the card. A Windows
/// older than 22H2 only says how much it is with files.
pub(super) fn resident(pid: u32) -> io::Result<super::Resident> {
    let own = counters::<PROCESS_MEMORY_COUNTERS_EX2>(pid).map(|now| now.PrivateWorkingSetSize);
    let own = own.or_else(|_| counters::<PROCESS_MEMORY_COUNTERS_EX>(pid).map(|now| now.WorkingSetSize))?;
    Ok(super::Resident { anon: own as u64 })
}

/// `T`: one of the structs that begin with `PROCESS_MEMORY_COUNTERS`.
fn counters<T: Default>(pid: u32) -> io::Result<T> {
    // SAFETY: a query-only handle, closed below.
    let process = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
    if process.is_null() {
        return Err(io::Error::last_os_error());
    }
    let mut counters = T::default();
    let size = mem::size_of::<T>() as u32;
    // SAFETY: a live handle and a counters buffer of `size` bytes.
    let read = unsafe {
        K32GetProcessMemoryInfo(
            process,
            (&mut counters as *mut T).cast::<PROCESS_MEMORY_COUNTERS>(),
            size,
        )
    };
    let error = io::Error::last_os_error();
    // SAFETY: the handle opened above.
    unsafe { CloseHandle(process) };
    if read == 0 { Err(error) } else { Ok(counters) }
}

pub(super) fn process(pid: u32) -> io::Result<ProcessMemory> {
    let counters: PROCESS_MEMORY_COUNTERS_EX = counters(pid)?;
    Ok(ProcessMemory {
        rss: counters.WorkingSetSize as u64,
        pss: counters.PrivateUsage as u64,
        pss_shmem: 0,
    })
}
