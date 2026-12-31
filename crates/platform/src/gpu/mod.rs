//! The GPUs a machine reports in `StatusFrame.gpus[]`: NVIDIA's through NVML, which is opened at
//! run time (`libnvidia-ml.so.1`, `nvml.dll`), and an Apple Silicon Mac's through Metal. No driver
//! is "no GPU", never an error.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod apple;
mod cuda;
mod faults;
mod monitor;

pub use cuda::{open as open_cuda, probe_cudnn_version};
pub use faults::{Fault, unwatched_gpus, watch_faults};
pub use monitor::{
    DeviceSnapshot, after_each_sample, cached_display_active, cached_gauge, cached_reading, cached_utilization,
    first_pass_pending, is_monitored, monitor_has_nvml, nvml_in_flight_since_ms, nvml_last_ok_ms, nvml_wedge_age_ms,
    reading_asked, start_monitor,
};

use crate::{Error, Result};
use nvml_wrapper::{
    Nvml,
    bitmasks::device::ThrottleReasons,
    enum_wrappers::device::{Clock, ComputeMode, TemperatureSensor},
    enums::device::UsedGpuMemory,
    error::NvmlError,
    struct_wrappers::device::{MemoryInfo, ProcessInfo},
};
use std::{
    collections::BTreeMap,
    sync::{
        Mutex, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
};

pub(super) static NVML: OnceLock<Nvml> = OnceLock::new();
static NVML_INIT: Mutex<()> = Mutex::new(());
static NVML_DISABLED: AtomicBool = AtomicBool::new(false);

/// Disables process-local NVML initialization for this process so arbiter-managed engines never
/// `dlopen` `libnvidia-ml.so` or open `/dev/nvidia*` file descriptors in the main process.
/// Child worker processes `exec` fresh and are unaffected.
pub fn disable_nvml() {
    NVML_DISABLED.store(true, Ordering::Release);
}

/// Returns true if [`disable_nvml`] was called in this process.
pub fn nvml_disabled() -> bool {
    NVML_DISABLED.load(Ordering::Acquire)
}

/// Returns the process-wide NVML handle, initializing it once on first success.
pub(super) fn nvml() -> std::result::Result<&'static Nvml, NvmlError> {
    if NVML_DISABLED.load(Ordering::Acquire) {
        return Err(NvmlError::DriverNotLoaded);
    }
    if let Some(nvml) = NVML.get() {
        return Ok(nvml);
    }
    let _guard = NVML_INIT.lock().unwrap_or_else(|e| e.into_inner());
    if NVML_DISABLED.load(Ordering::Acquire) {
        return Err(NvmlError::DriverNotLoaded);
    }
    if let Some(nvml) = NVML.get() {
        return Ok(nvml);
    }
    let initialized = Nvml::init()?;
    Ok(NVML.get_or_init(|| initialized))
}

/// One GPU: machine.proto `Gpu` fields 1-6, plus the memory class.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gpu {
    pub index: u32,
    pub name: String,
    pub uuid: String,
    pub pci_bus_id: String,
    pub memory_bytes: u64,
    pub driver: String,
    /// The lane rule's row: an NVIDIA card's compute capability (`9.0` on a Hopper), an Apple
    /// GPU's newest Metal family (`apple9`); empty when the driver does not say.
    pub capability: String,
    /// [`open_cuda`] reads it from CUDA's device attributes; the probe leaves it `None`.
    pub memory_class: Option<MemoryClass>,
}

/// How a GPU reaches host memory (design §6.2), which picks Runtime's memory policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryClass {
    /// Its own memory across PCIe or SXM: today's paging.
    Discrete,
    /// Its own memory plus coherent host memory (GH200, GB200, GB300).
    Coherent,
    /// One pool with the CPU (GB10, Jetson, Apple Silicon).
    Unified,
}

/// The oldest NVIDIA driver the stack's CUDA 13.0 runs on. The cozy-kernels wheel declares the same
/// (`cozy_kernels.DRIVER_FLOOR`), and cozy-runtime's `kernels.yaml` checks the two are equal.
pub const DRIVER_FLOOR: &str = if cfg!(windows) { "580.88" } else { "580.65.06" };

/// Why a GPU on `driver` cannot serve: it is older than [`DRIVER_FLOOR`]. `None` when it meets the
/// floor, or when the driver's version does not parse (CUDA then answers for itself).
pub fn below_floor(driver: &str) -> Option<String> {
    let version = |text: &str| {
        text.trim()
            .split('.')
            .map(|part| part.parse::<u32>().ok())
            .collect::<Option<Vec<u32>>>()
    };
    (version(driver)? < version(DRIVER_FLOOR)?).then(|| {
        format!(
            "the NVIDIA driver {driver} is too old, update it to {DRIVER_FLOOR} or newer"
        )
    })
}

/// The GPUs this process may use, and why any it cannot read is left out: a lost or unreadable GPU
/// costs that GPU, never the machine. `visible` is `CUDA_VISIBLE_DEVICES` as the caller's config
/// read it: indices or UUIDs, and an empty value hides every GPU.
pub fn probe(visible: Option<&str>) -> (Vec<Gpu>, Vec<String>) {
    if visible.is_some_and(|visible| visible.trim().is_empty()) {
        return (vec![], vec![]);
    }
    if let Some(gpus) = apple() {
        return (gpus, vec![]);
    }
    let nvml = match nvml() {
        Ok(nvml) => nvml,
        Err(
            NvmlError::LibloadingError(_) | NvmlError::DriverNotLoaded | NvmlError::LibraryNotFound,
        ) => {
            return (vec![], vec![]);
        }
        Err(error) => return (vec![], vec![format!("NVML did not start ({error}): no GPU is used")]),
    };
    let count = match nvml.device_count() {
        Ok(count) => count,
        Err(error) => return (vec![], vec![format!("NVML counts no GPUs ({error}): no GPU is used")]),
    };
    let driver = nvml.sys_driver_version().unwrap_or_default();
    let named: Option<Vec<&str>> = visible.map(|visible| visible.split(',').map(str::trim).collect());
    let read = |index: u32| -> Result<Gpu> {
        let device = nvml.device_by_index(index).map_err(failed("device"))?;
        Ok(Gpu {
            index,
            name: device.name().map_err(failed("name"))?,
            uuid: device.uuid().map_err(failed("uuid"))?,
            pci_bus_id: device.pci_info().map_err(failed("PCI info"))?.bus_id,
            memory_bytes: memory(device.memory_info())?.0,
            driver: driver.clone(),
            capability: device
                .cuda_compute_capability()
                .map_or(String::new(), |cc| format!("{}.{}", cc.major, cc.minor)),
            memory_class: None,
        })
    };
    let (mut gpus, mut problems) = (vec![], vec![]);
    for index in 0..count {
        match read(index) {
            Ok(gpu) => gpus.push(gpu),
            // One the caller hid by its index is none of its business.
            Err(_) if named.as_ref().is_some_and(|named| named.iter().all(|n| n.parse::<u32>().is_ok_and(|n| n != index))) => {}
            Err(error) => problems.push(format!("GPU {index} cannot be read ({error}): it is not used")),
        }
    }
    if let Some(named) = named {
        gpus.retain(|gpu| {
            named.contains(&gpu.index.to_string().as_str()) || named.contains(&gpu.uuid.as_str())
        });
    }
    (gpus, problems)
}

/// Probed GPU-to-GPU interconnect topology across the node's visible GPUs (probed once at boot
/// via NVML). Drives automatic Ulysses width selection and interconnect-calibrated latency scaling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InterconnectClass {
    /// All-to-all NVSwitch / full-mesh NVLink (H100/H200/B200 SXM, ~300–900 GB/s/GPU).
    NvSwitchFull,
    /// Pairwise NVLink islands (e.g. 2-GPU NVLink bridges on 4x/8x PCIe boards).
    /// `island_size` is the max connected clique over NVLink (typically 2).
    NvLinkIslands { island_size: u32 },
    /// PCIe Gen4/Gen5 with P2P or fast host-pinned copy (~25–64 GB/s/GPU).
    PcieFast,
    /// PCIe Gen3 / cross-NUMA / no-P2P host bounce (~10–16 GB/s/GPU).
    PcieSlow,
}

/// Probe pairwise GPU interconnect topology once at boot via NVML (`CUDA_VISIBLE_DEVICES` entries).
pub fn probe_interconnect(entries: &[&str]) -> InterconnectClass {
    use nvml_wrapper::enum_wrappers::device::{P2pCapabilitiesIndex, P2pStatus};
    let Ok(nvml) = nvml() else {
        return InterconnectClass::PcieSlow;
    };
    let devices: Option<Vec<_>> = entries
        .iter()
        .map(|entry| match entry.parse::<u32>() {
            Ok(index) => nvml.device_by_index(index).ok(),
            Err(_) => nvml.device_by_uuid(*entry).ok(),
        })
        .collect();
    let Some(devices) = devices.filter(|d| d.len() > 1) else {
        return InterconnectClass::PcieFast;
    };
    let n = devices.len();
    let mut nvlink_adj = vec![vec![false; n]; n];
    let mut all_nvlink = true;
    let mut any_nvlink = false;
    let mut all_p2p_read = true;
    for a in 0..n {
        for b in (a + 1)..n {
            let nv_ok = matches!(
                devices[a].p2p_status(&devices[b], P2pCapabilitiesIndex::NvLink),
                Ok(P2pStatus::Ok)
            ) && matches!(
                devices[b].p2p_status(&devices[a], P2pCapabilitiesIndex::NvLink),
                Ok(P2pStatus::Ok)
            );
            if nv_ok {
                nvlink_adj[a][b] = true;
                nvlink_adj[b][a] = true;
                any_nvlink = true;
            } else {
                all_nvlink = false;
            }
            let read_ok = matches!(
                devices[a].p2p_status(&devices[b], P2pCapabilitiesIndex::Read),
                Ok(P2pStatus::Ok)
            );
            if !read_ok {
                all_p2p_read = false;
            }
        }
    }
    if all_nvlink {
        return InterconnectClass::NvSwitchFull;
    }
    if any_nvlink {
        // Compute largest connected component size over NVLink edges.
        let mut visited = vec![false; n];
        let mut max_island = 1usize;
        for start in 0..n {
            if visited[start] {
                continue;
            }
            let mut stack = vec![start];
            visited[start] = true;
            let mut size = 0usize;
            while let Some(u) = stack.pop() {
                size += 1;
                for v in 0..n {
                    if nvlink_adj[u][v] && !visited[v] {
                        visited[v] = true;
                        stack.push(v);
                    }
                }
            }
            max_island = max_island.max(size);
        }
        return InterconnectClass::NvLinkIslands {
            island_size: max_island.max(2) as u32,
        };
    }
    let min_pcie_gen = devices
        .iter()
        .filter_map(|d| d.max_pcie_link_gen().ok())
        .min()
        .unwrap_or(0);
    if min_pcie_gen >= 4 && all_p2p_read {
        InterconnectClass::PcieFast
    } else {
        InterconnectClass::PcieSlow
    }
}

/// Whether every pair of these GPUs (`CUDA_VISIBLE_DEVICES` entries) reaches the other over
/// NVLink, as NVML reports peer access; false for fewer than two, or when NVML cannot say.
pub fn nvlinked(entries: &[&str]) -> bool {
    entries.len() > 1 && matches!(probe_interconnect(entries), InterconnectClass::NvSwitchFull)
}

/// An Apple Silicon Mac's GPU; `None` elsewhere, where NVML answers.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn apple() -> Option<Vec<Gpu>> {
    Some(apple::probe().into_iter().collect())
}
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn apple() -> Option<Vec<Gpu>> {
    None
}

/// One GPU opened for repeated reads (Engine's memory sampler reads it every second). Shares
/// the process-wide NVML handle.
pub struct Device {
    nvml: &'static Nvml,
    index: u32,
}

/// One reading of a GPU's memory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Reading {
    pub total: u64,
    pub free: u64,
    /// What every program holds, without the driver's reserve.
    pub used: u64,
    /// A desktop is initialized on it.
    pub display: bool,
    /// Device bytes the driver charges each process (pid -> bytes), compute and graphics (a
    /// desktop, a game) alike; `None` where it cannot account every one (a container whose pids
    /// are not the driver's, WDDM).
    pub processes: Option<BTreeMap<u32, u64>>,
}

/// Per-process GPU utilization reading with explicit device-level fallback (`design/liveness.md` §1).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GpuUtilization {
    /// Per-PID GPU utilization (%) from `nvmlDeviceGetProcessUtilization`, or `None` when
    /// NVML returned `NotSupported` / `NoPermission` / `FunctionNotFound`.
    pub per_pid: Option<BTreeMap<u32, u32>>,
    /// Highest sample timestamp (microseconds) seen, to pass as `last_seen_timestamp_us` next call.
    pub last_timestamp_us: u64,
    /// Device-level GPU busy% (`utilization_rates().gpu`), used as fallback when `per_pid` is
    /// unavailable or container PIDs do not match host PIDs.
    pub device_busy_percent: Option<u32>,
    /// True when NVML reports the GPU is lost / fallen off the bus.
    pub driver_fault: bool,
}

impl Device {
    /// `entry` as `CUDA_VISIBLE_DEVICES` spells it: an index, or a `GPU-…` UUID.
    pub fn open(entry: &str) -> Result<Self> {
        let nvml = nvml().map_err(failed("init"))?;
        let device = match entry.parse::<u32>() {
            Ok(index) => nvml.device_by_index(index),
            Err(_) => nvml.device_by_uuid(entry),
        }
        .map_err(failed("open device"))?;
        let index = device.index().map_err(failed("device index"))?;
        Ok(Self { nvml, index })
    }

    pub fn read(&self) -> Result<Reading> {
        let device = self
            .nvml
            .device_by_index(self.index)
            .map_err(failed("open device"))?;
        let info = device.memory_info();
        let used = info.as_ref().ok().map(|info| info.used);
        let (total, free) = memory(info)?;
        let used = used.unwrap_or(total.saturating_sub(free));
        let charged = |rows: Vec<ProcessInfo>| -> Option<Vec<(u32, u64)>> {
            rows.into_iter()
                .map(|row| match row.used_gpu_memory {
                    UsedGpuMemory::Used(bytes) => Some((row.pid, bytes)),
                    UsedGpuMemory::Unavailable => None,
                })
                .collect()
        };
        // A process in both lists (a CUDA program that also draws) is charged once: its larger.
        let graphics = device
            .running_graphics_processes()
            .ok()
            .and_then(charged);
        let processes = device
            .running_compute_processes()
            .ok()
            .and_then(charged)
            .zip(graphics)
            .map(|(compute, graphics)| {
                compute
                    .into_iter()
                    .chain(graphics)
                    .fold(BTreeMap::new(), |mut by, (pid, bytes)| {
                        let held: &mut u64 = by.entry(pid).or_default();
                        *held = (*held).max(bytes);
                        by
                    })
            });
        Ok(Reading {
            total,
            free,
            used,
            display: device.is_display_active().unwrap_or(false),
            processes,
        })
    }

    /// Its free bytes now (an integrated GPU's: the host's available memory), read alone.
    pub fn free(&self) -> Result<u64> {
        let device = self.nvml.device_by_index(self.index).map_err(failed("open device"))?;
        memory(device.memory_info()).map(|(_, free)| free)
    }

    /// Its gauges now (cl-1100, cl-1191). What the driver doesn't say is left out: a laptop's power limit, say.
    pub fn gauge(&self) -> Result<Gauge> {
        let device = self.nvml.device_by_index(self.index).map_err(failed("open device"))?;
        let busy = device.utilization_rates().map_err(failed("utilization"))?.gpu;
        let (memory_used_bytes, memory_total_bytes) = match device.memory_info() {
            Ok(info) => (info.used, info.total),
            answer => memory(answer).map(|(total, free)| (total.saturating_sub(free), total))?,
        };
        let watts = |mw: u32| (mw + 500) / 1000;
        Ok(Gauge {
            busy_percent: busy.min(100),
            memory_used_bytes,
            memory_total_bytes,
            power_w: device.power_usage().ok().map(watts),
            power_limit_w: device.enforced_power_limit().ok().map(watts).filter(|w| *w > 0),
            temperature_c: device.temperature(TemperatureSensor::Gpu).ok(),
            sm_mhz: device.clock_info(Clock::SM).ok(),
            sm_mhz_max: device.max_clock_info(Clock::SM).ok().filter(|mhz| *mhz > 0),
            throttles: limiting(device.current_throttle_reasons().unwrap_or(ThrottleReasons::empty())),
        })
    }

    /// Its bytes in use now, every process's, as `nvidia-smi` shows them (not the driver's reserve;
    /// an integrated GPU's: total less free).
    pub(crate) fn used(&self) -> Result<u64> {
        let device = self.nvml.device_by_index(self.index).map_err(failed("open device"))?;
        match device.memory_info() {
            Ok(info) => Ok(info.used),
            answer => memory(answer).map(|(total, free)| total.saturating_sub(free)),
        }
    }

    /// Per-process GPU utilization since `last_seen_timestamp_us` via `nvmlDeviceGetProcessUtilization`,
    /// alongside device-level `utilization_rates().gpu` as an explicit fallback when NVML returns
    /// `NotSupported` / `NoPermission` or when container PIDs do not match NVML's host PIDs.
    pub fn process_utilization(&self, last_seen_timestamp_us: u64) -> GpuUtilization {
        let device = match self.nvml.device_by_index(self.index) {
            Ok(device) => device,
            Err(NvmlError::GpuLost | NvmlError::Unknown) => {
                return GpuUtilization {
                    driver_fault: true,
                    ..Default::default()
                };
            }
            Err(_) => return GpuUtilization::default(),
        };

        let mut driver_fault = false;
        let device_busy_percent = match device.utilization_rates() {
            Ok(rates) => Some(rates.gpu.min(100)),
            Err(NvmlError::GpuLost) => {
                driver_fault = true;
                None
            }
            Err(_) => None,
        };

        let mut last_timestamp_us = last_seen_timestamp_us;
        let per_pid = match device.process_utilization_stats(last_seen_timestamp_us) {
            Ok(samples) => {
                let mut by_pid = BTreeMap::new();
                for sample in samples {
                    if sample.timestamp > last_timestamp_us {
                        last_timestamp_us = sample.timestamp;
                    }
                    let util = sample
                        .sm_util
                        .max(sample.mem_util)
                        .max(sample.enc_util)
                        .max(sample.dec_util)
                        .min(100);
                    let entry = by_pid.entry(sample.pid).or_insert(0);
                    *entry = (*entry).max(util);
                }
                Some(by_pid)
            }
            // No new samples since last_seen_timestamp_us: API IS supported, map is simply empty.
            Err(NvmlError::NotFound) => Some(BTreeMap::new()),
            // Driver/hardware/vGPU does not support per-process utilization: callers must fall back
            // explicitly to `device_busy_percent` or Rule 4.
            Err(NvmlError::NotSupported | NvmlError::NoPermission | NvmlError::FunctionNotFound) => {
                None
            }
            Err(NvmlError::GpuLost) => {
                driver_fault = true;
                None
            }
            Err(_) => None,
        };

        GpuUtilization {
            per_pid,
            last_timestamp_us,
            device_busy_percent,
            driver_fault,
        }
    }

    /// Whether its compute mode admits one context at a time (exclusive-process) or none
    /// (prohibited): a second process holding a context locks every other out. A driver that
    /// does not say shares it.
    pub fn exclusive(&self) -> Result<bool> {
        match self.nvml.device_by_index(self.index).and_then(|device| device.compute_mode()) {
            Ok(mode) => Ok(mode != ComputeMode::Default),
            Err(NvmlError::NotSupported) => Ok(false),
            Err(error) => Err(failed("compute mode")(error)),
        }
    }

    /// What the display it drives uses now: its graphics processes' bytes (0 where the driver
    /// does not attribute them), or None when it drives none.
    pub fn display_use(&self) -> Result<Option<u64>> {
        let device = self.nvml.device_by_index(self.index).map_err(failed("open device"))?;
        if !device.is_display_active().map_err(failed("display active"))? {
            return Ok(None);
        }
        let graphics = device.running_graphics_processes().unwrap_or_default();
        Ok(Some(graphics.iter().map(|row| match row.used_gpu_memory {
            UsedGpuMemory::Used(bytes) => bytes,
            UsedGpuMemory::Unavailable => 0,
        }).sum()))
    }

    pub fn display_active(&self) -> Result<bool> {
        self.nvml
            .device_by_index(self.index)
            .and_then(|device| device.is_display_active())
            .map_err(failed("display active"))
    }
}

/// One GPU's bytes in use as the driver reads them ([`Device::used`]): when a [`Peak`] began and
/// at its fullest. With its clocks while busy (readings NVML calls idle left out), so a slowed
/// host shows in every call: the SM clock's mean and lowest against the card's maximum, the
/// limits the driver applied (power cap, thermal, hardware slowdown) and the share of busy
/// readings under one, the share under a heat limit (cl-913) and under a power limit its host set (cl-1161), the busy time they
/// cover, the hottest temperature, the highest power draw, and the power limit the driver enforced against the card's default.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct Used {
    pub gpu: u32,
    pub before_bytes: u64,
    pub peak_bytes: u64,
    pub sm_mhz_limit: u32,
    pub sm_mhz_mean: u32,
    pub sm_mhz_low: u32,
    pub throttles: Vec<&'static str>,
    pub throttled_share: f32,
    pub heat_share: f32,
    /// The share of its busy readings at a power cap while its limit is under [`POWER_FLOOR`] of its default.
    pub capped_share: f32,
    pub busy_ms: u64,
    pub temperature_max_c: u32,
    pub power_max_w: u32,
    /// The power limit the driver enforces and the card's default; 0: the driver doesn't say.
    pub power_limit_w: u32,
    pub power_default_w: u32,
}

/// A GPU busy this long in a call was under load: its readings judge its heat.
pub const LOADED_MS: u64 = 20_000;
/// Held back for heat (or at a host's power cap) for more than this share of its busy readings: slowed.
pub const HOT_SHARE: f32 = 0.5;
/// An enforced power limit under this share of the card's default is its host's, not the card's rating (cl-1161: hiroyuki's RTX
/// 4090 held to about 160 of its 450 W ran at 876 MHz, 2.8× slower).
pub const POWER_FLOOR: f32 = 0.8;

/// `limit_w` is under [`POWER_FLOOR`] of `default_w`, both known.
pub fn under_floor(limit_w: u32, default_w: u32) -> bool {
    limit_w > 0 && default_w > 0 && (limit_w as f32) < POWER_FLOOR * default_w as f32
}

impl Used {
    /// It was under load in the call.
    pub fn loaded(&self) -> bool {
        self.busy_ms >= LOADED_MS
    }

    /// Under load, the driver held it back for heat most of the time.
    pub fn hot(&self) -> bool {
        self.loaded() && self.heat_share > HOT_SHARE
    }

    /// Under load, it ran at a power limit its host set well under its default most of the time.
    pub fn capped(&self) -> bool {
        self.loaded() && self.capped_share > HOT_SHARE
    }

    /// Hot or capped: its runs are slower than its card's.
    pub fn slowed(&self) -> bool {
        self.hot() || self.capped()
    }
}

/// The driver's clock limits a busy reading can carry, by name.
const THROTTLES: [(ThrottleReasons, &str); 6] = [
    (ThrottleReasons::SW_POWER_CAP, "power_cap"),
    (ThrottleReasons::HW_SLOWDOWN, "hw_slowdown"),
    (ThrottleReasons::SW_THERMAL_SLOWDOWN, "sw_thermal"),
    (ThrottleReasons::HW_THERMAL_SLOWDOWN, "hw_thermal"),
    (ThrottleReasons::HW_POWER_BRAKE_SLOWDOWN, "power_brake"),
    (ThrottleReasons::APPLICATIONS_CLOCKS_SETTING, "app_clocks"),
];

/// One GPU's gauges at an instant, as a machine's page and `cozy machine show` give them (cl-1191, Paul 11-17: "like what runpod has"):
/// the share of its last sample period a kernel ran (`nvidia-smi`'s GPU-Util), its memory in use of its total, its power draw against
/// the limit its driver enforces, its temperature, its SM clock against its most, and the limits holding that clock back now.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Gauge {
    pub busy_percent: u32,
    pub memory_used_bytes: u64,
    pub memory_total_bytes: u64,
    pub power_w: Option<u32>,
    pub power_limit_w: Option<u32>,
    pub temperature_c: Option<u32>,
    pub sm_mhz: Option<u32>,
    pub sm_mhz_max: Option<u32>,
    /// By [`THROTTLES`]' names, but for `app_clocks`: a clock its owner set, not a limit it hit.
    pub throttles: Vec<&'static str>,
}

/// The limits in `reasons` that hold a GPU back now.
fn limiting(reasons: ThrottleReasons) -> Vec<&'static str> {
    THROTTLES.iter().filter(|(r, name)| *name != "app_clocks" && reasons.contains(*r)).map(|(_, name)| *name).collect()
}

/// The limits that are heat's: the driver slowing the card to cool it, and the hardware slowdown that heat raises. A power cap
/// is heat's only where the host set the limit under the card's rating ([`POWER_FLOOR`]), which [`Used::capped`] counts apart.
fn heat() -> ThrottleReasons {
    ThrottleReasons::SW_THERMAL_SLOWDOWN | ThrottleReasons::HW_THERMAL_SLOWDOWN | ThrottleReasons::HW_SLOWDOWN
}

/// How often a call's GPUs are read.
const EVERY_MS: u64 = 100;

/// A call's clock readings of one GPU, summed into [`Used`], with its enforced and default power limits in W.
struct Clocks {
    busy: u32,
    mhz_sum: u64,
    low: u32,
    throttled: u32,
    hot: u32,
    capped: u32,
    seen: ThrottleReasons,
    temperature: u32,
    power_mw: u32,
    power: (u32, u32),
}

impl Clocks {
    fn new(power: (u32, u32)) -> Self {
        Self { busy: 0, mhz_sum: 0, low: 0, throttled: 0, hot: 0, capped: 0, seen: ThrottleReasons::empty(), temperature: 0, power_mw: 0, power }
    }

    fn read(&mut self, device: &Device) {
        let Ok(gpu) = device.nvml.device_by_index(device.index) else { return };
        let temperature = gpu.temperature(TemperatureSensor::Gpu).unwrap_or(0);
        let power_mw = gpu.power_usage().unwrap_or(0);
        let reasons = gpu.current_throttle_reasons().unwrap_or(ThrottleReasons::empty());
        match gpu.clock_info(Clock::SM) {
            Ok(mhz) => self.add(mhz, reasons, temperature, power_mw),
            Err(_) => self.add(0, ThrottleReasons::GPU_IDLE, temperature, power_mw),
        }
    }

    fn add(&mut self, mhz: u32, reasons: ThrottleReasons, temperature: u32, power_mw: u32) {
        self.temperature = self.temperature.max(temperature);
        self.power_mw = self.power_mw.max(power_mw);
        if reasons.contains(ThrottleReasons::GPU_IDLE) {
            return;
        }
        self.busy += 1;
        self.mhz_sum += u64::from(mhz);
        self.low = if self.busy == 1 { mhz } else { self.low.min(mhz) };
        let limited = THROTTLES.iter().fold(ThrottleReasons::empty(), |all, (r, _)| all | (reasons & *r));
        self.throttled += u32::from(!limited.is_empty());
        self.hot += u32::from(reasons.intersects(heat()));
        self.capped += u32::from(reasons.contains(ThrottleReasons::SW_POWER_CAP) && under_floor(self.power.0, self.power.1));
        self.seen |= limited;
    }

    fn fill(&self, used: &mut Used, limit: u32) {
        used.sm_mhz_limit = limit;
        if self.busy > 0 {
            used.sm_mhz_mean = (self.mhz_sum / u64::from(self.busy)) as u32;
            used.sm_mhz_low = self.low;
            used.throttled_share = self.throttled as f32 / self.busy as f32;
            used.heat_share = self.hot as f32 / self.busy as f32;
            used.capped_share = self.capped as f32 / self.busy as f32;
        }
        (used.power_limit_w, used.power_default_w) = self.power;
        used.busy_ms = u64::from(self.busy) * EVERY_MS;
        used.throttles = THROTTLES.iter().filter(|(r, _)| self.seen.contains(*r)).map(|(_, n)| *n).collect();
        used.temperature_max_c = self.temperature;
        used.power_max_w = self.power_mw / 1000;
    }
}

/// One recorded reading of a GPU, as a call's thread takes one every 100 ms: what a replay feeds in place of NVML's
/// (`machine.gpu_samples`, cl-913), so a throttling host's readings go through the real path. `reasons` are the driver's limits
/// in force by [`THROTTLES`]' names, and `idle`; `power_limit_w` and `power_default_w` the limits its driver said (0: unknown).
#[derive(Clone, Debug, Default, serde::Deserialize)]
#[serde(default)]
pub struct Sample {
    pub gpu: u32,
    pub used_bytes: u64,
    pub sm_mhz: u32,
    pub sm_mhz_limit: u32,
    pub reasons: Vec<String>,
    pub temperature_c: u32,
    pub power_w: u32,
    pub power_limit_w: u32,
    pub power_default_w: u32,
    /// What a machine's live gauges show of it (cl-1191): its busy share and its card's memory.
    pub busy_percent: u32,
    pub total_bytes: u64,
}

impl Sample {
    /// This reading as the GPU's own gauges would give it ([`Device::gauge`]).
    pub fn gauge(&self) -> Gauge {
        let known = |n: u32| (n > 0).then_some(n);
        Gauge {
            busy_percent: self.busy_percent.min(100),
            memory_used_bytes: self.used_bytes,
            memory_total_bytes: self.total_bytes,
            power_w: Some(self.power_w),
            power_limit_w: known(self.power_limit_w),
            temperature_c: Some(self.temperature_c),
            sm_mhz: Some(self.sm_mhz),
            sm_mhz_max: known(self.sm_mhz_limit),
            throttles: limiting(self.reasons()),
        }
    }

    fn reasons(&self) -> ThrottleReasons {
        self.reasons.iter().fold(ThrottleReasons::empty(), |all, name| match name.as_str() {
            "idle" => all | ThrottleReasons::GPU_IDLE,
            name => all | THROTTLES.iter().find(|(_, n)| *n == name).map_or(ThrottleReasons::empty(), |(r, _)| *r),
        })
    }
}

/// Told, once per GPU, that the call has slowed it most of its load so far ([`Used::slowed`]): what it read until then.
pub type Slowed = Box<dyn FnMut(&Used) + Send>;

/// Where a call's readings come from: its GPUs through NVML, or recorded ones, each GPU's in turn, from the first again
/// once they run out.
enum Source {
    Live(Vec<Device>),
    Recorded(Vec<Vec<Sample>>),
}

/// Per-row source owned alongside its `Used` record so filtering out an unreadable GPU can never
/// shift subsequent rows onto a different device.
enum RowSource {
    Live(Device),
    Recorded(Vec<Sample>),
}

struct Row {
    source: RowSource,
    used: Used,
    clocks: Clocks,
    limit: u32,
    next: usize,
    said: bool,
}

/// Bounded wait for `gpu-peak` to return its collected samples on `Peak::end` / `Drop` so a wedged
/// NVIDIA driver (`os_acquire_rwlock_read`) can never deadlock run cleanup (`cl-1435`).
const PEAK_JOIN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(2);

/// A call's GPUs, read every 100 ms on a thread of its own from [`Peak::watch`] until
/// [`Peak::end`] (or its drop). A GPU NVML cannot open is left out.
pub struct Peak {
    stop: Option<std::sync::mpsc::Sender<()>>,
    done: Option<std::sync::mpsc::Receiver<Vec<Used>>>,
}

impl Peak {
    /// `entries` as `CUDA_VISIBLE_DEVICES` spells them; None for none.
    pub fn watch(entries: Vec<String>, hot: Option<Slowed>) -> Option<Peak> {
        if entries.is_empty() {
            return None;
        }
        Self::spawn(move || Source::Live(entries.iter().filter_map(|entry| Device::open(entry).ok()).collect()), hot)
    }

    /// Recorded readings in place of the GPUs' own, by GPU; None for none.
    pub fn replay(samples: Vec<Sample>, hot: Option<Slowed>) -> Option<Peak> {
        let mut gpus: BTreeMap<u32, Vec<Sample>> = BTreeMap::new();
        for sample in samples {
            gpus.entry(sample.gpu).or_default().push(sample);
        }
        if gpus.is_empty() {
            return None;
        }
        Self::spawn(move || Source::Recorded(gpus.into_values().collect()), hot)
    }

    fn spawn(source: impl FnOnce() -> Source + Send + 'static, mut hot: Option<Slowed>) -> Option<Peak> {
        let (stop, stopped) = std::sync::mpsc::channel::<()>();
        let (done_tx, done_rx) = std::sync::mpsc::sync_channel::<Vec<Used>>(1);
        let thread = std::thread::Builder::new().name("gpu-peak".into()).spawn(move || {
            let source = source();
            // Each GPU's row owns its device/recording source so filtering never misaligns indices.
            let mut rows: Vec<Row> = match source {
                Source::Live(devices) => devices
                    .into_iter()
                    .filter_map(|d| {
                        let bytes = d.used().ok()?;
                        let gpu = d.nvml.device_by_index(d.index).ok();
                        let limit = gpu.as_ref().and_then(|gpu| gpu.max_clock_info(Clock::SM).ok()).unwrap_or(0);
                        let watts = |mw: std::result::Result<u32, NvmlError>| mw.map_or(0, |mw| mw / 1000);
                        let power = gpu.as_ref().map_or((0, 0), |gpu| (watts(gpu.enforced_power_limit()), watts(gpu.power_management_limit_default())));
                        let index = d.index;
                        Some(Row {
                            source: RowSource::Live(d),
                            used: Used { gpu: index, before_bytes: bytes, peak_bytes: bytes, ..Used::default() },
                            clocks: Clocks::new(power),
                            limit,
                            next: 0,
                            said: false,
                        })
                    })
                    .collect(),
                Source::Recorded(gpus) => gpus
                    .into_iter()
                    .filter(|samples| !samples.is_empty())
                    .map(|samples| {
                        let first = &samples[0];
                        let power = (first.power_limit_w, first.power_default_w);
                        let used = Used { gpu: first.gpu, before_bytes: first.used_bytes, peak_bytes: first.used_bytes, ..Used::default() };
                        let limit = first.sm_mhz_limit;
                        Row {
                            source: RowSource::Recorded(samples),
                            used,
                            clocks: Clocks::new(power),
                            limit,
                            next: 0,
                            said: false,
                        }
                    })
                    .collect(),
            };
            while let Err(std::sync::mpsc::RecvTimeoutError::Timeout) = stopped.recv_timeout(std::time::Duration::from_millis(EVERY_MS)) {
                for row in &mut rows {
                    match &row.source {
                        RowSource::Live(device) => {
                            row.used.peak_bytes = row.used.peak_bytes.max(device.used().unwrap_or(0));
                            row.clocks.read(device);
                        }
                        RowSource::Recorded(samples) => {
                            let sample = &samples[row.next % samples.len()];
                            row.next += 1;
                            row.used.peak_bytes = row.used.peak_bytes.max(sample.used_bytes);
                            row.limit = row.limit.max(sample.sm_mhz_limit);
                            row.clocks.add(sample.sm_mhz, sample.reasons(), sample.temperature_c, sample.power_w * 1000);
                        }
                    }
                    if let Some(hot) = hot.as_mut().filter(|_| !row.said) {
                        let mut now = row.used.clone();
                        row.clocks.fill(&mut now, row.limit);
                        if now.slowed() {
                            row.said = true;
                            hot(&now);
                        }
                    }
                }
            }
            let out: Vec<Used> = rows
                .into_iter()
                .map(|mut row| {
                    row.clocks.fill(&mut row.used, row.limit);
                    row.used
                })
                .collect();
            let _ = done_tx.send(out);
        });
        thread.ok().map(|_| Peak { stop: Some(stop), done: Some(done_rx) })
    }

    pub fn end(mut self) -> Vec<Used> {
        self.stop.take();
        self.done
            .take()
            .and_then(|done| done.recv_timeout(PEAK_JOIN_TIMEOUT).ok())
            .unwrap_or_default()
    }
}

impl Drop for Peak {
    fn drop(&mut self) {
        self.stop.take();
        if let Some(done) = self.done.take() {
            let _ = done.recv_timeout(PEAK_JOIN_TIMEOUT);
        }
    }
}

/// A GPU's (total, free) memory from NVML's answer. An integrated GPU (GB10) has no
/// framebuffer, so NVML answers NotSupported: its memory is what this process may hold of the
/// host's (`host_memory::limit`, and the live budget under it).
fn memory(answer: std::result::Result<MemoryInfo, NvmlError>) -> Result<(u64, u64)> {
    match answer {
        Ok(memory) => Ok((memory.total, memory.free)),
        Err(NvmlError::NotSupported) => {
            let total = crate::contain::host_memory::limit();
            let free = u64::try_from(crate::contain::host_memory::read().available).ok();
            match total.zip(free) {
                Some((total, free)) => Ok((total, free.min(total))),
                None => Err(failed("memory info")(NvmlError::NotSupported)),
            }
        }
        Err(error) => Err(failed("memory info")(error)),
    }
}

fn failed(op: &'static str) -> impl FnOnce(NvmlError) -> Error {
    move |error| Error::Gpu {
        op,
        detail: error.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peak_replay_tracks_each_gpu_and_drops_cleanly() {
        let samples = vec![
            Sample { gpu: 0, used_bytes: 100, sm_mhz: 1500, sm_mhz_limit: 2000, ..Sample::default() },
            Sample { gpu: 0, used_bytes: 400, sm_mhz: 1600, sm_mhz_limit: 2000, ..Sample::default() },
            Sample { gpu: 2, used_bytes: 200, sm_mhz: 1700, sm_mhz_limit: 2100, ..Sample::default() },
            Sample { gpu: 2, used_bytes: 900, sm_mhz: 1800, sm_mhz_limit: 2100, ..Sample::default() },
        ];
        let peak = Peak::replay(samples.clone(), None).expect("replay starts");
        std::thread::sleep(std::time::Duration::from_millis(250));
        let used = peak.end();
        assert_eq!(used.len(), 2);
        assert_eq!(used[0].gpu, 0);
        assert_eq!(used[0].before_bytes, 100);
        assert_eq!(used[0].peak_bytes, 400);
        assert_eq!(used[1].gpu, 2);
        assert_eq!(used[1].before_bytes, 200);
        assert_eq!(used[1].peak_bytes, 900);

        // Dropping without calling `.end()` stops and joins the sampling thread cleanly.
        let peak = Peak::replay(samples, None).expect("replay starts");
        drop(peak);
    }
}
