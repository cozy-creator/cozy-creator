//! Native seams for Cozy-managed project processes: explicit descriptor hygiene, basic
//! process core-dump suppression, and owned-process observation. This is NOT an OS filesystem,
//! VM, network, or arbitrary-custom-Python sandbox. OS-owned core/swap policy is outside it.
#![allow(unsafe_code)]
use crate::Result;
use std::process::Command;

/// No core of a trusted parent, set before it handles secrets (Windows: no fault dialog, no heap in its error
/// reports). The compiled parent never restores it. This does not constrain an external host administrator or OS snapshots.
pub fn disable_project_parent_dumps() -> Result<()> {
    imp::parent_cores()
}

/// This process writes no core, nor does what it starts, and it stays dumpable (cl-984): its /proc and descriptors open to the same user.
pub fn limit_own_cores() -> Result<()> {
    imp::own_cores()
}

/// Prevents the spawned child (and any process it execs) from gaining new privileges via
/// setuid/setgid binaries or file capabilities (`PR_SET_NO_NEW_PRIVS` on Linux; no-op elsewhere;
/// `cl-1416` / RB-12).
pub fn no_new_privs(command: &mut Command) -> Result<()> {
    imp::no_new_privs(command)
}

/// A managed descendant still alive (including a stuck kernel process) prevents a seal receipt.
pub fn project_scope_quiescent(scope: &crate::contain::Scope) -> Result<bool> {
    imp::quiescent(scope)
}

#[cfg(unix)]
mod imp {
    use super::*;
    use std::{io, os::unix::process::CommandExt};

    /// Neither a core file nor, on Linux, a crash handler: 1 is the one value at which the kernel starts none. An inherited hard limit of 0
    /// stays, as only root raises one.
    pub(super) fn no_core() -> io::Result<()> {
        let mut limit = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
        // SAFETY: plain syscalls that fill or read `limit`; a child may make them before its exec.
        unsafe {
            if libc::getrlimit(libc::RLIMIT_CORE, &mut limit) < 0 {
                return Err(io::Error::last_os_error());
            }
            limit.rlim_max = limit.rlim_max.min(if cfg!(target_os = "linux") { 1 } else { 0 });
            limit.rlim_cur = limit.rlim_max;
            if libc::setrlimit(libc::RLIMIT_CORE, &limit) < 0 {
                return Err(io::Error::last_os_error());
            }
        }
        Ok(())
    }

    pub(super) fn parent_cores() -> Result<()> {
        no_core()?;
        #[cfg(target_os = "linux")]
        // SAFETY: scalar arguments only.
        if unsafe { libc::prctl(libc::PR_SET_DUMPABLE, 0, 0, 0, 0) } < 0 {
            return Err(io::Error::last_os_error().into());
        }
        Ok(())
    }

    pub(super) fn own_cores() -> Result<()> {
        Ok(no_core()?)
    }

    pub(super) fn no_new_privs(command: &mut Command) -> Result<()> {
        #[cfg(target_os = "linux")]
        {
            // SAFETY: `prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)` is an async-signal-safe syscall
            // taking scalar arguments only.
            unsafe {
                command.pre_exec(|| {
                    if libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) < 0 {
                        return Err(io::Error::last_os_error());
                    }
                    Ok(())
                });
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = command;
        }
        Ok(())
    }

    pub(super) fn quiescent(scope: &crate::contain::Scope) -> Result<bool> {
        #[cfg(target_os = "linux")]
        {
            match scope.processes() {
                Ok(count) => Ok(count == 0),
                Err(error) => {
                    let error: io::Error = error.into();
                    if error.kind() == io::ErrorKind::NotFound {
                        Ok(true)
                    } else {
                        Err(error.into())
                    }
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = scope;
            Err(crate::Error::Unsupported {
                seam: crate::Seam::PrivateExecution,
                os: crate::Os::CURRENT,
            })
        }
    }
}

#[cfg(not(unix))]
mod imp {
    use super::*;
    fn unsupported() -> crate::Error {
        crate::Error::Unsupported {
            seam: crate::Seam::PrivateExecution,
            os: crate::Os::CURRENT,
        }
    }
    /// Windows writes a process's memory out only through Windows Error Reporting: this process (and the provider it starts,
    /// which inherits its error mode) shows no fault dialog holding it, and its reports carry no heap (cl-1049). Process-local:
    /// no registry, no other process.
    #[cfg(windows)]
    pub(super) fn parent_cores() -> Result<()> {
        use windows_sys::Win32::System::{
            Diagnostics::Debug::{GetErrorMode, SEM_FAILCRITICALERRORS, SEM_NOGPFAULTERRORBOX, SetErrorMode},
            ErrorReporting::{WER_FAULT_REPORTING_FLAG_NOHEAP, WerSetFlags},
        };
        // SAFETY: scalar arguments only.
        let status = unsafe {
            SetErrorMode(GetErrorMode() | SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
            WerSetFlags(WER_FAULT_REPORTING_FLAG_NOHEAP)
        };
        if status < 0 {
            return Err(std::io::Error::from_raw_os_error(status).into());
        }
        Ok(())
    }
    #[cfg(not(windows))]
    pub(super) fn parent_cores() -> Result<()> {
        Err(unsupported())
    }
    pub(super) fn own_cores() -> Result<()> {
        Err(unsupported())
    }
    pub(super) fn no_new_privs(_: &mut Command) -> Result<()> {
        Ok(())
    }
    pub(super) fn quiescent(scope: &crate::contain::Scope) -> Result<bool> {
        Ok(scope.processes()? == 0)
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use std::os::unix::process::CommandExt;

    /// The limit left, soft and hard, where the hard one was `inherited`: tried in a child, as it can't be raised again.
    fn left(inherited: u64) -> Vec<String> {
        let mut child = Command::new("cat");
        // SAFETY: plain syscalls; the first reads a constant.
        unsafe {
            child.arg("/proc/self/limits").pre_exec(move || {
                let limit = libc::rlimit { rlim_cur: inherited, rlim_max: inherited };
                if libc::setrlimit(libc::RLIMIT_CORE, &limit) < 0 { return Err(std::io::Error::last_os_error()); }
                imp::no_core()
            });
        }
        let said = String::from_utf8(child.output().unwrap().stdout).unwrap();
        let line = said.lines().find_map(|line| line.strip_prefix("Max core file size")).unwrap();
        line.split_whitespace().take(2).map(str::to_owned).collect()
    }

    /// 1 is the one value at which Linux starts no crash handler either. Where only 0 is allowed, it stays.
    #[test]
    fn the_limit_left_starts_no_crash_handler() {
        assert_eq!(left(4096), ["1", "1"]);
        assert_eq!(left(0), ["0", "0"]);
    }
}
