//! A process that looks stuck in the kernel, for tests of `platform::contain::all_stuck`: in the D state, with nothing moving, until
//! it's killed. It waits as a `vfork` does, for a child that never gets on.
#[cfg(target_os = "linux")]
fn main() {
    let parent = std::process::id();
    let flags = libc::c_long::from(libc::CLONE_VFORK | libc::SIGCHLD);
    // SAFETY: the child has memory of its own, as with `fork` in a process of one thread, and only waits for its parent's end.
    unsafe {
        if libc::syscall(libc::SYS_clone, flags, 0_usize, 0_usize, 0_usize, 0_usize) == 0 {
            while matches!(platform::process::die_with_parent(parent), Ok(true)) {
                libc::pause();
            }
            libc::_exit(1);
        }
    }
}
#[cfg(not(target_os = "linux"))]
fn main() {}
