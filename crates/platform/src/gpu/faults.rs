//! Driver faults on NVIDIA GPUs (NVML Xid events): one thread per GPU blocked in NVML's event wait,
//! woken by each fault. Linux only; elsewhere, or on a GPU that reports none, nothing is watched.
use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

/// GPUs whose NVML fault watcher lost its event set and is backing off to reconnect (RB-11).
static UNWATCHED_GPUS: Mutex<BTreeSet<u32>> = Mutex::new(BTreeSet::new());

/// Returns GPU indices whose fault watcher is currently disconnected / re-registering (RB-11).
pub fn unwatched_gpus() -> Vec<u32> {
    UNWATCHED_GPUS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .copied()
        .collect()
}

/// A fault the driver reported on a GPU, or the GPU lost.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fault {
    /// As nvidia-smi numbers it.
    pub index: u32,
    pub uuid: String,
    /// The Xid; `None` when NVML lost the GPU (fallen off the bus).
    pub xid: Option<u64>,
}

impl Fault {
    /// Whether the fault indicates a hardware-fatal GPU condition that must put the GPU
    /// `out_of_service` (`GpuLost`, Xid 79 fallen off bus, 48/95 uncorrectable ECC,
    /// 119/120 GSP error; RB-2).
    pub fn is_hardware_fatal(&self) -> bool {
        match self.xid {
            None => true,
            Some(48 | 79 | 95 | 119 | 120) => true,
            Some(_) => false,
        }
    }

    /// Whether the Xid is a context-local fault attributed to a single process (13: graphics
    /// engine exception, 31: GPU memory page fault, 43: GPU stopped processing). Because NVML
    /// Xid events carry no PID, co-resident runs should rely on per-process CUDA sticky error
    /// attribution instead of being blindly collateral-killed (RB-2).
    pub fn is_context_local(&self) -> bool {
        matches!(self.xid, Some(13 | 31 | 43))
    }

    /// Whether the work on its GPU fails: every Xid but those that only record what already
    /// happened (45: cleanup after a process ended; 63: a row remap recorded; 92: a corrected-ECC
    /// rate).
    pub fn fails_work(&self) -> bool {
        !matches!(self.xid, Some(45 | 63 | 92))
    }
}

impl std::fmt::Display for Fault {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Some(xid) = self.xid else {
            return write!(formatter, "GPU {} was lost (fallen off the bus)", self.index);
        };
        let what = match xid {
            13 => "graphics engine exception",
            31 => "GPU memory page fault",
            43 => "GPU stopped processing",
            48 => "double-bit ECC error",
            74 => "NVLink error",
            79 => "fallen off the bus",
            94 => "contained ECC error",
            95 => "uncontained ECC error",
            109 => "context switch timeout",
            119 | 120 => "GSP error",
            _ => "NVIDIA's Xid catalog names it",
        };
        write!(formatter, "GPU {} reported Xid {xid} ({what})", self.index)
    }
}

/// Calls `on`, in place of the last one given, with every fault the driver reports on any GPU, from one thread per
/// GPU, for as long as this process lives. A GPU that cannot report faults is skipped with a warning.
#[cfg(target_os = "linux")]
pub fn watch_faults(on: Arc<dyn Fn(Fault) + Send + Sync>) {
    // A machine that restarts in this process gives its own; the threads are the process's.
    static ON: Mutex<Option<Arc<dyn Fn(Fault) + Send + Sync>>> = Mutex::new(None);
    if ON.lock().unwrap_or_else(|e| e.into_inner()).replace(on).is_some() {
        return;
    }
    let on = |fault: Fault| {
        let on = ON.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some(on) = on {
            on(fault);
        }
    };
    use nvml_wrapper::{
        bitmasks::event::EventTypes,
        enums::event::XidError,
        error::{NvmlError, NvmlErrorWithSource},
    };
    let (nvml, count) = match super::nvml().and_then(|nvml| Ok((nvml, nvml.device_count()?))) {
        Ok(found) => found,
        Err(error) => {
            // The next machine tries again.
            ON.lock().unwrap_or_else(|e| e.into_inner()).take();
            return tracing::warn!("GPU faults are not watched: {error}");
        }
    };
    for index in 0..count {
        let watched = std::thread::Builder::new().name(format!("gpu{index}-faults")).spawn(move || {
            const WAIT_TIMEOUT_MS: u32 = 5_000;
            const FAST_TIMEOUT_THRESHOLD: std::time::Duration = std::time::Duration::from_millis(250);
            const FAST_TIMEOUT_BACKOFF: std::time::Duration = std::time::Duration::from_millis(500);
            const INITIAL_RECONNECT_BACKOFF: std::time::Duration = std::time::Duration::from_secs(2);
            const MAX_RECONNECT_BACKOFF: std::time::Duration = std::time::Duration::from_secs(60);

            let mut backoff = INITIAL_RECONNECT_BACKOFF;
            let mut was_unwatched = false;
            let mut warned_disconnect = false;

            loop {
                let registered = (|| -> Result<_, NvmlErrorWithSource> {
                    let device = nvml.device_by_index(index)?;
                    let set = nvml.create_event_set()?;
                    Ok((
                        device.uuid().unwrap_or_default(),
                        device.register_events(EventTypes::CRITICAL_XID_ERROR, set)?,
                    ))
                })();
                let (uuid, set) = match registered {
                    Ok(watching) => {
                        UNWATCHED_GPUS
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .remove(&index);
                        if was_unwatched {
                            tracing::info!("GPU {index}'s fault watcher reconnected");
                        }
                        backoff = INITIAL_RECONNECT_BACKOFF;
                        warned_disconnect = false;
                        watching
                    }
                    Err(error) if matches!(error.error, NvmlError::NotSupported) => {
                        return tracing::warn!("GPU {index}'s faults are not watched: {error}");
                    }
                    Err(error) => {
                        UNWATCHED_GPUS
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .insert(index);
                        if !warned_disconnect {
                            tracing::warn!(
                                "GPU {index}'s faults are currently unwatched ({error}); retrying with backoff"
                            );
                            warned_disconnect = true;
                        } else {
                            tracing::debug!(
                                "GPU {index}'s fault watcher re-registration failed ({error}); retrying in {}s",
                                backoff.as_secs()
                            );
                        }
                        was_unwatched = true;
                        std::thread::sleep(backoff);
                        backoff = (backoff.saturating_mul(2)).min(MAX_RECONNECT_BACKOFF);
                        continue;
                    }
                };

                loop {
                    // Use a bounded finite wait (never i32::MAX, which can overflow NVML's internal
                    // timeout arithmetic and return Timeout immediately in a 100% CPU busy loop), and
                    // back off if the driver returns Timeout faster than requested.
                    let began = std::time::Instant::now();
                    match set.wait(WAIT_TIMEOUT_MS) {
                        Ok(event) => {
                            let xid = match event.event_data {
                                Some(XidError::Value(xid)) => xid,
                                Some(XidError::Unknown) | None => 0,
                            };
                            on(Fault { index, uuid: uuid.clone(), xid: Some(xid) });
                        }
                        Err(NvmlError::Timeout) => {
                            if began.elapsed() < FAST_TIMEOUT_THRESHOLD {
                                std::thread::sleep(FAST_TIMEOUT_BACKOFF);
                            }
                        }
                        Err(NvmlError::GpuLost) => {
                            on(Fault { index, uuid: uuid.clone(), xid: None });
                            UNWATCHED_GPUS
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .insert(index);
                            was_unwatched = true;
                            tracing::warn!(
                                "GPU {index} was lost (NvmlError::GpuLost); backing off before re-registering fault watcher"
                            );
                            std::thread::sleep(backoff);
                            backoff = (backoff.saturating_mul(2)).min(MAX_RECONNECT_BACKOFF);
                            break;
                        }
                        Err(error) => {
                            UNWATCHED_GPUS
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .insert(index);
                            was_unwatched = true;
                            tracing::warn!(
                                "GPU {index}'s fault watcher interrupted ({error}); backing off before re-registering"
                            );
                            std::thread::sleep(backoff);
                            backoff = (backoff.saturating_mul(2)).min(MAX_RECONNECT_BACKOFF);
                            break;
                        }
                    }
                }
            }
        });
        if let Err(error) = watched {
            tracing::warn!("GPU {index}'s faults are not watched: {error}");
        }
    }
}

#[cfg(not(target_os = "linux"))]
pub fn watch_faults(_: Arc<dyn Fn(Fault) + Send + Sync>) {}
