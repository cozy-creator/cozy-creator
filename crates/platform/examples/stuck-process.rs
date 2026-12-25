//! A process that looks stuck in the kernel, for tests of `platform::contain::all_stuck`: in the D state, with nothing moving, until
//! it's killed. It waits as a `vfork` does, for a child that never gets on.
#[cfg(target_os = "linux")]
fn main() {
    let flags = libc::c_long::from(libc::CLONE_VFORK | libc::SIGCHLD);
    // SAFETY: the child has memory of its own, as with `fork`, and only waits for its parent's end.
    unsafe {
        if libc::syscall(libc::SYS_clone, flags, 0_usize, 0_usize, 0_usize, 0_usize) == 0 {
            libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL);
            loop {
                libc::pause();
            }
        }
    }
}
#[cfg(not(target_os = "linux"))]
fn main() {}
