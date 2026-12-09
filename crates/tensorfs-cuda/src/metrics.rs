//! The GPU half of `metrics`: a device's PCI address and its pinned host→device ceiling.
#![allow(unsafe_code)]

use std::ffi::c_void;
use std::time::Instant;

use tensorfs::io::{ceiling_keep, ceiling_known};

use crate::cuda::{self, Result};

const H2D_PROBE: usize = 128 << 20;

/// CUDA device `device`'s PCI address as sysfs names it (`0000:65:00.0`).
pub(crate) fn pci_address(device: i32) -> Option<String> {
    let dev = cuda::device_at(device).ok()?;
    let attr = |a| cuda::attribute(dev, a).ok();
    Some(format!(
        "{:04x}:{:02x}:{:02x}.0",
        attr(cuda::ATTR_PCI_DOMAIN_ID)?,
        attr(cuda::ATTR_PCI_BUS_ID)?,
        attr(cuda::ATTR_PCI_DEVICE_ID)?
    ))
}

/// Pinned host→device GB/s on CUDA device `device`, and the streams that reached it: kept this
/// boot, else measured on its primary context.
pub(crate) fn h2d(device: i32) -> Option<(f64, u32)> {
    let key = h2d_key(device)?;
    if let Some(&[gbps, streams]) = ceiling_known(&key).as_deref() {
        return Some((gbps, streams as u32));
    }
    let (dev, ctx) = cuda::primary_context(device).ok()?;
    let retained = PrimaryContext(dev);
    // SAFETY: `retained` keeps `ctx` retained for the duration of this scope.
    let _c = unsafe { cuda::CtxGuard::enter(ctx) }.ok()?;
    let (gbps, streams) = measure_h2d(device, ctx, retained)
        .inspect_err(|e| tracing::warn!("tensorfs: no H2D ceiling: {e}"))
        .ok()?;
    ceiling_keep(&key, &[gbps, streams as f64]);
    Some((gbps, streams))
}

/// A run of `bytes` copied to GPU `gpu` in `ns`: one faster than its kept H2D ceiling (none
/// until `ceiling` measures it) raises it.
pub(crate) fn h2d_run(gpu: i32, bytes: u64, ns: u64) {
    let key = h2d_key(gpu);
    if let Some(kept) = key.as_deref().and_then(ceiling_known) {
        let rate = bytes as f64 / ns.max(1) as f64;
        if rate > kept[0] {
            ceiling_keep(
                key.as_deref().unwrap(),
                &[rate, kept.get(1).copied().unwrap_or(1.0)],
            );
        }
    }
}

/// A GPU's ceiling key: its UUID and the driver. Made once a process: every copy run asks it.
pub(super) fn h2d_key(device: i32) -> Option<String> {
    static KEYS: std::sync::Mutex<std::collections::BTreeMap<i32, String>> = std::sync::Mutex::new(std::collections::BTreeMap::new());
    if let Some(key) = KEYS.lock().unwrap_or_else(|e| e.into_inner()).get(&device) {
        return Some(key.clone());
    }
    let dev = cuda::device_at(device).ok()?;
    let driver = std::fs::read_to_string("/sys/module/nvidia/version").unwrap_or_default();
    let key = format!("h2d {} {}", cuda::uuid(dev).ok()?, driver.trim());
    KEYS.lock().unwrap_or_else(|e| e.into_inner()).insert(device, key.clone());
    Some(key)
}

struct PrimaryContext(i32);
impl Drop for PrimaryContext {
    fn drop(&mut self) {
        if let Ok(driver) = cuda::driver() {
            // Balances this probe's successful primary-context retain.
            // SAFETY: balances this probe's successful primary-context retain.
            unsafe { (driver.primary_ctx_release)(self.0) };
        }
    }
}

/// Actual probe owners, including the context lease. A failed completion check retains this
/// owner box for process lifetime; no failed stream or allocation is ever reused.
struct ProbeResources {
    _context: PrimaryContext,
    ctx: cuda::CUcontext,
    device: i32,
    host: *mut c_void,
    dev: u64,
    streams: Vec<cuda::Stream>,
}

impl ProbeResources {
    fn drain(&self) -> Result<()> {
        let mut first = None;
        for stream in &self.streams {
            if let Err(error) = stream.drain() {
                first.get_or_insert(error);
            }
        }
        first.map_or(Ok(()), Err)
    }
}

/// Probe owner wrapper. `_producer` lives outside the boxed `resources` so `Drop` always releases
/// Varena's producer lease even when an allocation or stream cannot be freed.
struct Probe {
    _producer: varena::ProducerGuard,
    resources: Option<Box<ProbeResources>>,
}
impl Drop for Probe {
    fn drop(&mut self) {
        let Some(mut owners) = self.resources.take() else { return };
        let drained = owners
            .drain()
            // SAFETY: `owners._context` keeps `owners.ctx` retained through this drop.
            .and_then(|()| unsafe { cuda::CtxGuard::enter(owners.ctx) });
        let Ok(_context) = drained else {
            // Keep the owned streams, both allocations AND the primary-context lease.
            // Dropping raw pointer identities alone would not preserve their ownership.
            // `_producer` still drops after `Probe::drop` returns.
            std::mem::forget(owners);
            return;
        };
        let Ok(driver) = cuda::driver() else {
            std::mem::forget(owners);
            return;
        };
        // Every private stream has a checked completion proof before either allocation frees.
        // SAFETY: the probe allocated both buffers in its context, and every stream completed (checked above).
        unsafe {
            if owners.dev != 0 && varena::working::free_completed(owners.device, owners.dev).is_err() {
                // Only leak the failed VRAM pointer (left retained by Varena); never forget
                // `_producer` or the already-drained host buffer, streams, and context lease.
                owners.dev = 0;
            }
            if !owners.host.is_null() {
                (driver.mem_free_host)(owners.host);
                owners.host = std::ptr::null_mut();
            }
        }
        // Stream owners and the retained primary context release after the buffers.
        drop(owners);
    }
}

fn measure_h2d(device: i32, ctx: cuda::CUcontext, retained: PrimaryContext) -> Result<(f64, u32)> {
    let driver = cuda::driver()?;
    let mut probe = Probe {
        _producer: varena::enter_producer(device)?,
        resources: Some(Box::new(ProbeResources {
            _context: retained,
            ctx,
            device,
            host: std::ptr::null_mut(),
            dev: 0,
            streams: Vec::new(),
        })),
    };
    let p = probe.resources.as_mut().expect("probe owners live");
    // SAFETY: out-pointers into the probe's owned record; its context is current.
    unsafe {
        cuda::check(
            "cuMemHostAlloc",
            (driver.mem_host_alloc)(&mut p.host, H2D_PROBE, 0),
        )?;
        p.dev = cuda::allocate_ready(device, H2D_PROBE)?;
    }
    for _ in 0..4 {
        p.streams.push(cuda::Stream::new(device)?);
    }
    let mut best = (0.0, 1);
    for n in [1, 2, 4, 1, 2, 4, 1, 2, 4] {
        let piece = H2D_PROBE / n;
        let t = Instant::now();
        for (i, stream) in p.streams[..n].iter().enumerate() {
            // Both ranges lie inside the owned probe allocations.
            // SAFETY: both ranges lie inside the probe's own allocations, which outlive the synced copies.
            cuda::check("cuMemcpyHtoDAsync", unsafe {
                (driver.memcpy_htod_async)(
                    p.dev + (i * piece) as u64,
                    (p.host as *const u8).add(i * piece).cast(),
                    piece,
                    stream.raw() as _,
                )
            })?;
        }
        for stream in &p.streams[..n] {
            stream.drain()?;
        }
        let gbps = H2D_PROBE as f64 / t.elapsed().as_nanos() as f64;
        if gbps > best.0 {
            best = (gbps, n as u32);
        }
    }
    Ok(best)
}
