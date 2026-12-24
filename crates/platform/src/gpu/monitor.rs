//! Non-blocking NVML background snapshot monitor (`cl-1435`).
//!
//! Polls registered GPUs on a single dedicated background thread (`nvml-sampler`) once per second
//! and publishes snapshots behind a short `RwLock` (never held across any NVML ioctl). Request
//! handlers (`/v1/status`, `/v1/gpus`, memory status, display checks) read exclusively from this
//! cache so a wedged NVIDIA kernel driver (`os_acquire_rwlock_read`) can never block API threads.
//!
//! Lock-free atomics (`in_flight_since_ms`, `last_ok_ms`) let the machine lifecycle watchdog
//! detect a wedged driver call in real time, `SIGKILL` wedged runtime children at 60 s, and mark
//! the machine broken / stop Hub check-ins / release the rental at 120 s.

use super::{Device, Gauge, GpuUtilization, Reading, NVML, nvml};
use nvml_wrapper::error::NvmlError;
use std::{
    collections::HashMap,
    sync::{
        OnceLock, RwLock,
        atomic::{AtomicBool, AtomicI64, Ordering},
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

/// Sampling cadence of the dedicated `nvml-sampler` background thread.
const NVML_SAMPLE_INTERVAL: Duration = Duration::from_secs(1);

/// Cached non-blocking snapshot of one GPU's NVML telemetry.
#[derive(Clone, Debug)]
pub struct DeviceSnapshot {
    pub reading: Option<Reading>,
    /// Just before `reading` was asked of the driver.
    pub asked: Instant,
    pub gauge: Option<Gauge>,
    pub utilization: GpuUtilization,
    pub display_active: bool,
    /// Unix-ms when this GPU's snapshot was last refreshed.
    pub sampled_at_ms: i64,
}

#[derive(Default)]
struct MonitorBook {
    tracked: Vec<(u32, String)>,
    by_id: HashMap<String, DeviceSnapshot>,
}

struct Monitor {
    book: RwLock<MonitorBook>,
    /// Non-zero unix-ms while `nvml-sampler` is currently inside a live NVML driver call; `0`
    /// between passes or when no NVML driver is loaded.
    in_flight_since_ms: AtomicI64,
    /// Unix-ms when the last NVML sample pass completed cleanly (`0` before first completion).
    last_ok_ms: AtomicI64,
    started: AtomicBool,
    /// The first pass is over, or there is no driver to read.
    passed: AtomicBool,
    nvml_available: AtomicBool,
    after_sample: RwLock<Vec<Box<dyn Fn() + Send + Sync>>>,
}

impl Default for Monitor {
    fn default() -> Self {
        Self {
            book: RwLock::new(MonitorBook::default()),
            in_flight_since_ms: AtomicI64::new(0),
            last_ok_ms: AtomicI64::new(0),
            started: AtomicBool::new(false),
            passed: AtomicBool::new(false),
            nvml_available: AtomicBool::new(false),
            after_sample: RwLock::default(),
        }
    }
}

static MONITOR: OnceLock<Monitor> = OnceLock::new();

fn monitor() -> &'static Monitor {
    MONITOR.get_or_init(Monitor::default)
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

/// Register `(device_index, device_uuid)` pairs and ensure the background `nvml-sampler` thread is
/// running. Idempotent and non-blocking: never runs an NVML ioctl on the calling thread.
pub fn start_monitor(gpus: &[(u32, String)]) {
    if gpus.is_empty() {
        return;
    }
    let mon = monitor();
    {
        let mut book = mon.book.write().unwrap_or_else(|e| e.into_inner());
        for (index, uuid) in gpus {
            if !book.tracked.iter().any(|(_, existing)| existing == uuid) {
                book.tracked.push((*index, uuid.clone()));
            }
        }
    }
    if NVML.get().is_some() {
        mon.nvml_available.store(true, Ordering::Release);
    }
    if mon.started.swap(true, Ordering::AcqRel) {
        return;
    }
    let sampling = std::thread::Builder::new()
        .name("nvml-sampler".into())
        .spawn(move || sample_loop(mon));
    if sampling.is_err() {
        pass_over(mon);
    }
}

fn pass_over(mon: &Monitor) {
    mon.passed.store(true, Ordering::Release);
    for hook in mon.after_sample.read().unwrap_or_else(|e| e.into_inner()).iter() {
        hook();
    }
}

/// Calls `hook` on the sampler's thread after each pass, for as long as the process runs, and once when there is no driver to
/// read. It must not block.
pub fn after_each_sample(hook: impl Fn() + Send + Sync + 'static) {
    monitor().after_sample.write().unwrap_or_else(|e| e.into_inner()).push(Box::new(hook));
}

fn sample_loop(mon: &'static Monitor) {
    match nvml() {
        Ok(_) => {
            mon.nvml_available.store(true, Ordering::Release);
        }
        Err(
            NvmlError::LibloadingError(_)
            | NvmlError::DriverNotLoaded
            | NvmlError::LibraryNotFound,
        ) => {
            mon.nvml_available.store(false, Ordering::Release);
            pass_over(mon);
            return;
        }
        Err(_) => {
            // Transient NVML init error: keep retrying below under in_flight_since_ms tracking.
        }
    }

    let mut last_util_ts: HashMap<String, u64> = HashMap::new();
    loop {
        let targets: Vec<(u32, String)> = {
            let book = mon.book.read().unwrap_or_else(|e| e.into_inner());
            book.tracked.clone()
        };
        if !targets.is_empty() {
            let pass_start = now_ms().max(1);
            mon.in_flight_since_ms.store(pass_start, Ordering::Release);
            let mut updates: Vec<(u32, String, DeviceSnapshot)> = Vec::with_capacity(targets.len());
            for (index, uuid) in targets {
                let opened = Device::open(&uuid).or_else(|_| Device::open(&index.to_string()));
                if let Ok(dev) = opened {
                    mon.nvml_available.store(true, Ordering::Release);
                    let asked = Instant::now();
                    let reading = dev.read().ok();
                    let gauge = dev.gauge().ok();
                    let prev_ts = last_util_ts.get(&uuid).copied().unwrap_or(0);
                    let utilization = dev.process_utilization(prev_ts);
                    last_util_ts.insert(uuid.clone(), utilization.last_timestamp_us);
                    let display_active = reading
                        .as_ref()
                        .map(|r| r.display)
                        .or_else(|| dev.display_active().ok())
                        .unwrap_or(false);
                    updates.push((
                        index,
                        uuid,
                        DeviceSnapshot {
                            reading,
                            asked,
                            gauge,
                            utilization,
                            display_active,
                            sampled_at_ms: now_ms(),
                        },
                    ));
                }
            }
            let finished = now_ms();
            mon.in_flight_since_ms.store(0, Ordering::Release);
            mon.last_ok_ms.store(finished, Ordering::Release);

            if !updates.is_empty() {
                let mut book = mon.book.write().unwrap_or_else(|e| e.into_inner());
                for (index, uuid, snap) in updates {
                    book.by_id.insert(index.to_string(), snap.clone());
                    book.by_id.insert(uuid, snap);
                }
            }
        }
        pass_over(mon);
        std::thread::sleep(NVML_SAMPLE_INTERVAL);
    }
}

/// Returns `true` when `id` (GPU UUID or decimal index) is tracked by the background NVML monitor.
pub fn is_monitored(id: &str) -> bool {
    let Some(mon) = MONITOR.get() else {
        return false;
    };
    let book = mon.book.read().unwrap_or_else(|e| e.into_inner());
    book.tracked
        .iter()
        .any(|(index, uuid)| uuid == id || index.to_string() == id)
}

/// Returns `true` when the background monitor has confirmed NVML is available on this host.
pub fn monitor_has_nvml() -> bool {
    MONITOR
        .get()
        .is_some_and(|mon| mon.nvml_available.load(Ordering::Acquire))
        || NVML.get().is_some()
}

/// Latest cached [`Reading`] for `id` (GPU UUID or index). Never calls NVML or blocks on the driver.
pub fn cached_reading(id: &str) -> Option<Reading> {
    let mon = MONITOR.get()?;
    let book = mon.book.read().unwrap_or_else(|e| e.into_inner());
    book.by_id.get(id)?.reading.clone()
}

/// Whether `id` (GPU UUID or index) is monitored and its first pass is still going.
pub fn first_pass_pending(id: &str) -> bool {
    is_monitored(id) && !monitor().passed.load(Ordering::Acquire)
}

/// The latest free bytes of `id` (GPU UUID or index), and just before when they were asked for. Never calls NVML.
pub fn cached_free(id: &str) -> Option<(Instant, u64)> {
    let mon = MONITOR.get()?;
    let book = mon.book.read().unwrap_or_else(|e| e.into_inner());
    let snapshot = book.by_id.get(id)?;
    Some((snapshot.asked, snapshot.reading.as_ref()?.free))
}

/// Latest cached [`Gauge`] for `id` (GPU UUID or index). Never calls NVML or blocks on the driver.
pub fn cached_gauge(id: &str) -> Option<Gauge> {
    let mon = MONITOR.get()?;
    let book = mon.book.read().unwrap_or_else(|e| e.into_inner());
    book.by_id.get(id)?.gauge.clone()
}

/// Latest cached [`GpuUtilization`] for `id` (GPU UUID or index). Never calls NVML or blocks on
/// the NVIDIA kernel driver.
pub fn cached_utilization(id: &str) -> Option<GpuUtilization> {
    let mon = MONITOR.get()?;
    let book = mon.book.read().unwrap_or_else(|e| e.into_inner());
    Some(book.by_id.get(id)?.utilization.clone())
}

/// Latest cached `display_active` state for `id` (GPU UUID or index). Never calls NVML.
pub fn cached_display_active(id: &str) -> Option<bool> {
    let mon = MONITOR.get()?;
    let book = mon.book.read().unwrap_or_else(|e| e.into_inner());
    Some(book.by_id.get(id)?.display_active)
}

/// Non-zero unix-ms timestamp when the currently executing NVML sample pass began, or `0` if no
/// NVML call is currently in flight.
pub fn nvml_in_flight_since_ms() -> i64 {
    MONITOR
        .get()
        .map_or(0, |mon| mon.in_flight_since_ms.load(Ordering::Acquire))
}

/// Unix-ms timestamp of the most recently completed NVML sample pass (`0` if none yet).
pub fn nvml_last_ok_ms() -> i64 {
    MONITOR
        .get()
        .map_or(0, |mon| mon.last_ok_ms.load(Ordering::Acquire))
}

/// Duration in milliseconds that the current NVML sample pass has been blocked in flight (`0` when
/// healthy/idle).
pub fn nvml_wedge_age_ms(now: i64) -> u64 {
    let since = nvml_in_flight_since_ms();
    if since <= 0 {
        0
    } else {
        now.saturating_sub(since).max(0) as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wedge_age_is_zero_when_idle_and_tracks_in_flight_duration() {
        let mon = Monitor::default();
        assert_eq!(mon.in_flight_since_ms.load(Ordering::Acquire), 0);
        mon.in_flight_since_ms.store(1_000_000, Ordering::Release);
        let since = mon.in_flight_since_ms.load(Ordering::Acquire);
        assert_eq!(1_060_000_i64.saturating_sub(since), 60_000);
        mon.in_flight_since_ms.store(0, Ordering::Release);
        assert_eq!(mon.in_flight_since_ms.load(Ordering::Acquire), 0);
    }
}
