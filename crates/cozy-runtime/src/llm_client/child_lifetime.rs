//! Replacement must cross both barriers in order. The process handle owns
//! the exit verdict. A positive driver reading extends the wait.
use std::io;

pub(super) fn wait_for_release(
    wait_exit: impl FnOnce() -> io::Result<()>,
    mut gpu_bytes: impl FnMut() -> Option<u64>,
    mut poll: impl FnMut(),
) -> io::Result<()> {
    wait_exit()?;
    let mut draining = false;
    loop {
        match gpu_bytes() {
            Some(0) => return Ok(()),
            Some(_) => draining = true,
            None if !draining => return Ok(()), // No per-PID telemetry on this platform.
            None => {
                return Err(io::Error::other(
                    "lost GPU telemetry during cozy-llama teardown",
                ));
            }
        }
        poll();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn pro47_no_replacement_before_child_exit_and_driver_release() {
        use std::process::{Command, Stdio};
        use std::sync::mpsc;
        let mut child = Command::new("sh")
            .args(["-c", "read -r value || exit 0"])
            .stdin(Stdio::piped())
            .spawn()
            .unwrap();
        let stdin = child.stdin.take().unwrap();
        let (phase, event) = mpsc::channel();
        let (advance, drain) = mpsc::channel();
        let join = std::thread::spawn(move || {
            let mut readings = [Some(5459 << 20), Some(1), Some(0)].into_iter();
            wait_for_release(
                || {
                    phase.send("waiting").unwrap();
                    child.wait()?;
                    phase.send("exited").unwrap();
                    Ok(())
                },
                || readings.next().unwrap(),
                || {
                    phase.send("draining").unwrap();
                    drain.recv().unwrap();
                },
            )
            .unwrap();
            phase.send("spawn").unwrap();
        });
        assert_eq!(event.recv().unwrap(), "waiting");
        assert!(event.try_recv().is_err());
        drop(stdin);
        assert_eq!(event.recv().unwrap(), "exited");
        for _ in 0..2 {
            assert_eq!(event.recv().unwrap(), "draining");
            assert!(event.try_recv().is_err());
            advance.send(()).unwrap();
        }
        assert_eq!(event.recv().unwrap(), "spawn");
        join.join().unwrap();
    }

    #[test]
    fn pro47_failed_exit_or_lost_drain_evidence_blocks_replacement() {
        assert!(
            wait_for_release(
                || Err(io::Error::other("exit unknown")),
                || panic!("premature probe"),
                || panic!()
            )
            .is_err()
        );
        let mut readings = [Some(1), None].into_iter();
        assert!(wait_for_release(|| Ok(()), || readings.next().unwrap(), || {}).is_err());
        assert!(wait_for_release(|| Ok(()), || None, || panic!()).is_ok());
    }
}
