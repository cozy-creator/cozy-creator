//! Shared Wasmtime sandbox primitives: `TrackingLimits`, condvar-woken `WatchdogGuard`,
//! `EventBudget`, `CancelSignal`, error classification, and `inspect_component_world()`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
#[cfg(feature = "wasm")]
use std::time::{Duration, Instant};

#[cfg(feature = "wasm")]
use crate::{
    WIT_MEDIA_CONTRACT_VERSION, WIT_PLUGIN_HOST_INTERFACE, WIT_WORKFLOW_HOST_INTERFACE,
};
use crate::{WasmError, WasmSandboxConfig, validate_wasm_bytes};

#[derive(Default)]
struct WatchdogSignal {
    canceled: bool,
    #[cfg_attr(not(feature = "wasm"), allow(dead_code))]
    done: bool,
}

/// Condvar-backed cooperative cancellation handle shared between the host caller,
/// `WatchdogGuard`, and running Wasmtime stores.
#[derive(Clone)]
pub struct CancelSignal {
    flag: Arc<AtomicBool>,
    #[cfg_attr(not(feature = "wasm"), allow(dead_code))]
    external_flag: bool,
    wake: Arc<(Mutex<WatchdogSignal>, Condvar)>,
}

impl Default for CancelSignal {
    fn default() -> Self {
        Self::new()
    }
}

impl CancelSignal {
    /// Create a fresh self-owned cancellation signal with zero-polling condvar wakeup.
    pub fn new() -> Self {
        Self {
            flag: Arc::new(AtomicBool::new(false)),
            external_flag: false,
            wake: Arc::new((Mutex::new(WatchdogSignal::default()), Condvar::new())),
        }
    }

    /// Wrap an existing `Arc<AtomicBool>` cancellation flag. Calling [`Self::cancel`] wakes the
    /// watchdog immediately; flipping the raw `Arc<AtomicBool>` externally is also observed on
    /// `epoch_poll_interval`.
    pub fn from_flag(flag: Arc<AtomicBool>) -> Self {
        Self {
            flag,
            external_flag: true,
            wake: Arc::new((Mutex::new(WatchdogSignal::default()), Condvar::new())),
        }
    }

    /// Trigger cancellation and wake the epoch watchdog immediately.
    pub fn cancel(&self) {
        self.flag.store(true, Ordering::Release);
        let mut sig = self.wake.0.lock().unwrap_or_else(|e| e.into_inner());
        sig.canceled = true;
        self.wake.1.notify_all();
    }

    /// Lock-free check whether cancellation has been requested.
    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::Acquire)
    }

    /// Access the underlying atomic flag for sharing with child run dispatchers.
    pub fn flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.flag)
    }
}

/// Inspected Component Model imports and exports of a `.wasm` binary (`@0.2.0` worlds).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComponentWorldInfo {
    pub imports: Vec<String>,
    pub exports: Vec<String>,
    pub imports_plugin_host: bool,
    pub imports_workflow_host: bool,
    pub imports_cozy_media: bool,
    pub exports_invoke: bool,
    pub exports_describe: bool,
    pub exports_run: bool,
    pub disallowed_imports: Vec<String>,
}

/// Per-invocation count and byte budget enforced on guest-emitted events across
/// both the plugin (`cozy:plugin@0.2.0`) and workflow (`cozy:workflow@0.2.0`) worlds.
pub struct EventBudget {
    max_preview_count: usize,
    max_total_preview_bytes: u64,
    preview_count: usize,
    total_preview_bytes: u64,
    max_progress_events: usize,
    max_total_progress_bytes: u64,
    progress_events: usize,
    total_progress_bytes: u64,
    progress_warned: bool,
    max_log_events: usize,
    max_total_log_bytes: u64,
    log_events: usize,
    total_log_bytes: u64,
    log_warned: bool,
}

impl EventBudget {
    pub fn from_config(cfg: &WasmSandboxConfig) -> Self {
        Self {
            max_preview_count: cfg.max_preview_count,
            max_total_preview_bytes: cfg.max_total_preview_bytes,
            preview_count: 0,
            total_preview_bytes: 0,
            max_progress_events: cfg.max_progress_events,
            max_total_progress_bytes: cfg.max_total_progress_bytes,
            progress_events: 0,
            total_progress_bytes: 0,
            progress_warned: false,
            max_log_events: cfg.max_log_events,
            max_total_log_bytes: cfg.max_total_log_bytes,
            log_events: 0,
            total_log_bytes: 0,
            log_warned: false,
        }
    }

    pub fn disabled() -> Self {
        Self {
            max_preview_count: 0,
            max_total_preview_bytes: 0,
            preview_count: 0,
            total_preview_bytes: 0,
            max_progress_events: 0,
            max_total_progress_bytes: 0,
            progress_events: 0,
            total_progress_bytes: 0,
            progress_warned: true,
            max_log_events: 0,
            max_total_log_bytes: 0,
            log_events: 0,
            total_log_bytes: 0,
            log_warned: true,
        }
    }

    pub fn consume_preview(&mut self, bytes: usize) -> Result<(), String> {
        if self.preview_count >= self.max_preview_count {
            return Err(format!(
                "preview_count_limit_exceeded: invocation exceeded max {} preview frames",
                self.max_preview_count
            ));
        }
        let next_bytes = self.total_preview_bytes.saturating_add(bytes as u64);
        if next_bytes > self.max_total_preview_bytes {
            return Err(format!(
                "preview_budget_exceeded: total preview bytes ({next_bytes}) exceeds {} byte limit",
                self.max_total_preview_bytes
            ));
        }
        self.preview_count += 1;
        self.total_preview_bytes = next_bytes;
        Ok(())
    }

    pub fn consume_progress(&mut self, bytes: usize, scope_id: &str) -> bool {
        if self.progress_events >= self.max_progress_events {
            if !self.progress_warned {
                self.progress_warned = true;
                tracing::warn!(
                    scope_id,
                    max_progress_events = self.max_progress_events,
                    "wasm guest exceeded per-invocation progress event count cap; dropping further progress events"
                );
            }
            return false;
        }
        let next_bytes = self.total_progress_bytes.saturating_add(bytes as u64);
        if next_bytes > self.max_total_progress_bytes {
            if !self.progress_warned {
                self.progress_warned = true;
                tracing::warn!(
                    scope_id,
                    max_total_progress_bytes = self.max_total_progress_bytes,
                    "wasm guest exceeded per-invocation progress byte budget; dropping further progress events"
                );
            }
            return false;
        }
        self.progress_events += 1;
        self.total_progress_bytes = next_bytes;
        true
    }

    pub fn consume_log(&mut self, bytes: usize, scope_id: &str) -> bool {
        if self.log_events >= self.max_log_events {
            if !self.log_warned {
                self.log_warned = true;
                tracing::warn!(
                    scope_id,
                    max_log_events = self.max_log_events,
                    "wasm guest exceeded per-invocation log event count cap; dropping further log events"
                );
            }
            return false;
        }
        let next_bytes = self.total_log_bytes.saturating_add(bytes as u64);
        if next_bytes > self.max_total_log_bytes {
            if !self.log_warned {
                self.log_warned = true;
                tracing::warn!(
                    scope_id,
                    max_total_log_bytes = self.max_total_log_bytes,
                    "wasm guest exceeded per-invocation log byte budget; dropping further log events"
                );
            }
            return false;
        }
        self.log_events += 1;
        self.total_log_bytes = next_bytes;
        true
    }
}

#[cfg(feature = "wasm")]
pub(crate) mod wasmtime_support {
    use super::*;
    use wasmtime::component::Component;
    use wasmtime::{
        Config, Engine, OptLevel, ResourceLimiter, StoreLimits, StoreLimitsBuilder, Trap,
    };

    /// Per-store memory and table limiter tracking aggregate linear memory growth across memories.
    pub(crate) struct TrackingLimits {
        inner: StoreLimits,
        max_memory_bytes: usize,
        total_memory_bytes: usize,
        pub(crate) memory_denied: bool,
    }

    impl TrackingLimits {
        pub(crate) fn new(max_memory_bytes: usize, max_table_elements: usize) -> Self {
            let inner = StoreLimitsBuilder::new()
                .memory_size(max_memory_bytes)
                .table_elements(max_table_elements)
                .instances(10)
                .tables(10)
                .memories(2)
                .trap_on_grow_failure(false)
                .build();
            Self {
                inner,
                max_memory_bytes,
                total_memory_bytes: 0,
                memory_denied: false,
            }
        }
    }

    impl ResourceLimiter for TrackingLimits {
        fn memory_growing(
            &mut self,
            current: usize,
            desired: usize,
            maximum: Option<usize>,
        ) -> wasmtime::Result<bool> {
            let next_total = self
                .total_memory_bytes
                .saturating_sub(current)
                .saturating_add(desired);
            if next_total > self.max_memory_bytes {
                self.memory_denied = true;
                return Ok(false);
            }
            match self.inner.memory_growing(current, desired, maximum) {
                Ok(true) => {
                    self.total_memory_bytes = next_total;
                    Ok(true)
                }
                Ok(false) => {
                    self.memory_denied = true;
                    Ok(false)
                }
                Err(err) => {
                    self.memory_denied = true;
                    Err(err)
                }
            }
        }

        fn table_growing(
            &mut self,
            current: usize,
            desired: usize,
            maximum: Option<usize>,
        ) -> wasmtime::Result<bool> {
            self.inner.table_growing(current, desired, maximum)
        }

        fn instances(&self) -> usize {
            self.inner.instances()
        }

        fn tables(&self) -> usize {
            self.inner.tables()
        }

        fn memories(&self) -> usize {
            self.inner.memories()
        }
    }

    /// Condvar-woken epoch-interruption watchdog guard that joins cleanly on drop.
    pub(crate) struct WatchdogGuard {
        wake: Arc<(Mutex<WatchdogSignal>, Condvar)>,
        handle: Option<std::thread::JoinHandle<()>>,
    }

    impl WatchdogGuard {
        pub(crate) fn spawn(
            engine: Engine,
            cancel: CancelSignal,
            timed_out: Arc<AtomicBool>,
            deadline: Option<Instant>,
            poll_interval: Duration,
            on_timeout: Option<Box<dyn FnOnce() + Send>>,
        ) -> Result<Self, WasmError> {
            let wake = Arc::clone(&cancel.wake);
            let wake_bg = Arc::clone(&wake);
            let external_flag = cancel.external_flag;
            let cancel_flag = cancel.flag();
            let handle = std::thread::Builder::new()
                .name("cozy-wasm-epoch".into())
                .spawn(move || {
                    let mut on_timeout = on_timeout;
                    let mut sig = wake_bg.0.lock().unwrap_or_else(|e| e.into_inner());
                    loop {
                        if sig.done {
                            break;
                        }
                        if sig.canceled || cancel_flag.load(Ordering::Acquire) {
                            drop(sig);
                            engine.increment_epoch();
                            break;
                        }
                        match deadline {
                            Some(dl) => {
                                let now = Instant::now();
                                if now >= dl {
                                    drop(sig);
                                    timed_out.store(true, Ordering::Release);
                                    if let Some(cb) = on_timeout.take() {
                                        cb();
                                    }
                                    engine.increment_epoch();
                                    break;
                                }
                                let remaining = dl.saturating_duration_since(now);
                                let wait_dur = if external_flag {
                                    remaining.min(poll_interval)
                                } else {
                                    remaining
                                };
                                let (next, _) = wake_bg
                                    .1
                                    .wait_timeout(sig, wait_dur)
                                    .unwrap_or_else(|e| e.into_inner());
                                sig = next;
                            }
                            None => {
                                if external_flag {
                                    let (next, _) = wake_bg
                                        .1
                                        .wait_timeout(sig, poll_interval)
                                        .unwrap_or_else(|e| e.into_inner());
                                    sig = next;
                                } else {
                                    sig = wake_bg
                                        .1
                                        .wait(sig)
                                        .unwrap_or_else(|e| e.into_inner());
                                }
                            }
                        }
                    }
                })
                .map_err(|e| WasmError::Io(format!("failed to spawn epoch watchdog: {e}")))?;
            Ok(Self {
                wake,
                handle: Some(handle),
            })
        }
    }

    impl Drop for WatchdogGuard {
        fn drop(&mut self) {
            {
                let mut sig = self.wake.0.lock().unwrap_or_else(|e| e.into_inner());
                sig.done = true;
                self.wake.1.notify_all();
            }
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
        }
    }

    /// Build the canonical zero-WASI Wasmtime engine used by both plugins and workflows.
    pub(crate) fn build_sandbox_engine() -> Result<Engine, WasmError> {
        let mut engine_cfg = Config::new();
        engine_cfg.wasm_component_model(true);
        engine_cfg.consume_fuel(true);
        engine_cfg.epoch_interruption(true);
        engine_cfg.cranelift_opt_level(OptLevel::Speed);
        Engine::new(&engine_cfg).map_err(|e| WasmError::Compile(format!("engine init: {e}")))
    }

    pub(crate) fn classify_error(
        limits: &TrackingLimits,
        err: wasmtime::Error,
        cancelled: bool,
        timed_out: bool,
    ) -> WasmError {
        if cancelled {
            return WasmError::Cancelled;
        }
        if timed_out {
            return WasmError::TimedOut;
        }
        if let Some(trap) = err.downcast_ref::<Trap>() {
            match trap {
                Trap::Interrupt => return WasmError::Cancelled,
                Trap::OutOfFuel => return WasmError::FuelExhausted,
                _ => {}
            }
        }
        let msg = format!("{err:#}");
        if limits.memory_denied
            || msg.contains("memory minimum size")
            || msg.contains("exceeds memory limits")
            || msg.contains("memory_size")
            || msg.contains("failed to grow memory")
        {
            return WasmError::MemoryLimitExceeded(msg);
        }
        if msg.contains("all fuel consumed") || msg.contains("out of fuel") {
            return WasmError::FuelExhausted;
        }
        if msg.contains("epoch") && msg.contains("interrupt") {
            return WasmError::Cancelled;
        }
        WasmError::Trap(msg)
    }

    /// Inspect a `.wasm` component binary's WIT imports and exports without instantiating it.
    ///
    /// Verifies `@0.2.0` Cozy interfaces (`cozy:plugin/host@0.2.0`, `cozy:workflow/host@0.2.0`,
    /// `cozy:media/ops@0.2.0`) and flags any WASI, `@0.1.0`, or unknown imports as disallowed.
    pub fn inspect_component_world(bytes: &[u8]) -> Result<ComponentWorldInfo, WasmError> {
        let _ = validate_wasm_bytes(bytes, None)?;
        let engine = build_sandbox_engine()?;
        let component =
            Component::new(&engine, bytes).map_err(|e| WasmError::Compile(format!("{e}")))?;
        let ty = component.component_type();
        let imports: Vec<String> = ty.imports(&engine).map(|(name, _)| name.to_owned()).collect();
        let exports: Vec<String> = ty.exports(&engine).map(|(name, _)| name.to_owned()).collect();
        let imports_plugin_host = imports.iter().any(|i| i == WIT_PLUGIN_HOST_INTERFACE);
        let imports_workflow_host = imports.iter().any(|i| i == WIT_WORKFLOW_HOST_INTERFACE);
        let imports_cozy_media = imports.iter().any(|i| i == WIT_MEDIA_CONTRACT_VERSION);
        let exports_invoke = exports.iter().any(|e| e == "invoke");
        let exports_describe = exports.iter().any(|e| e == "describe");
        let exports_run = exports.iter().any(|e| e == "run");
        let disallowed_imports = imports
            .iter()
            .filter(|name| {
                let s = name.as_str();
                s != WIT_PLUGIN_HOST_INTERFACE
                    && s != WIT_WORKFLOW_HOST_INTERFACE
                    && s != WIT_MEDIA_CONTRACT_VERSION
            })
            .cloned()
            .collect();
        Ok(ComponentWorldInfo {
            imports,
            exports,
            imports_plugin_host,
            imports_workflow_host,
            imports_cozy_media,
            exports_invoke,
            exports_describe,
            exports_run,
            disallowed_imports,
        })
    }
}

#[cfg(feature = "wasm")]
pub use wasmtime_support::inspect_component_world;

#[cfg(not(feature = "wasm"))]
pub fn inspect_component_world(bytes: &[u8]) -> Result<ComponentWorldInfo, WasmError> {
    let _ = validate_wasm_bytes(bytes, None)?;
    Err(WasmError::Disabled)
}
