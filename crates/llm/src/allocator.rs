//! `varena` allocator bridge for `ggml-cuda`.
//!
//! Exports `extern "C"` callbacks (`cozy_varena_cuda_alloc`, `cozy_varena_cuda_free`)
//! matching `ggml_backend_cuda_allocator` from
//! `patches/0001-ggml-cuda-external-device-memory.patch`.
//!
//! Every allocation `ggml-cuda` makes (weights, KV cache, recurrent state, compute scratch,
//! cuBLAS workspaces) flows through one `AllocatorBridge`, keeping the process inside `varena`'s
//! unified GPU memory budget alongside diffusion models.
//!
//! - With `--features cuda`, `VarenaBackend` calls `varena` directly as a statically linked `rlib`.
//! - Without `--features cuda`, `AccountingBackend` enforces the same budget/pointer-table/free
//!   invariants purely in host bookkeeping so `cargo check` and unit tests run with zero GPU.

#![allow(unsafe_code)]

use std::collections::HashMap;
use std::ffi::{c_int, c_void};
use std::sync::{Arc, Mutex};
#[cfg(any(test, all(feature = "llama", feature = "cuda")))]
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

use crate::ffi::GgmlBackendCudaAllocator;

/// Budget error returned when a device allocation cannot be satisfied.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AllocError {
    #[error("device {device} budget exhausted: requested {requested} B, available {available} B")]
    Exhausted {
        device: i32,
        requested: usize,
        available: usize,
    },
    #[error("zero-byte allocation requested on device {device}")]
    ZeroSize { device: i32 },
    #[error("cannot uninstall allocator on device {device}: {active} active allocation(s) still live")]
    ActiveAllocations { device: i32, active: u64 },
    #[error("varena backend error on device {device}: {message}")]
    Backend { device: i32, message: String },
}

/// Snapshot of allocator accounting for telemetry (`executor_api::Metrics` / `LoadFacts`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BudgetSnapshot {
    pub budget_bytes: Option<u64>,
    pub live_bytes: u64,
    pub peak_bytes: u64,
    pub active_allocations: u64,
    pub total_allocations: u64,
    pub total_bytes_allocated: u64,
    pub total_frees: u64,
    pub refused_allocations: u64,
    pub mismatched_frees: u64,
}

/// Low-level device allocation backend behind `AllocatorBridge`.
pub trait DeviceBackend: Send + Sync {
    /// Allocate `size` bytes on `device`, returning an opaque device address (non-zero) and
    /// backend token.
    fn alloc_raw(&self, device: i32, size: usize) -> Result<(usize, u64), AllocError>;
    /// Release a previously allocated device address and backend token.
    fn free_raw(&self, device: i32, addr: usize, token: u64, size: usize);
    /// Return idle, unpinned physical VRAM pages on `device` back to the CUDA driver.
    fn reclaim_idle(&self, _device: i32) -> u64 {
        0
    }
    /// Query `(free_bytes, capacity_bytes)` on `device` when backed by a real GPU allocator.
    fn device_vram_room(&self, _device: i32) -> Option<(u64, u64)> {
        None
    }
    /// Push a software VRAM cap (bytes) into the underlying GPU allocator (`varena::GpuMemoryManager::set_vram_cap`).
    fn set_vram_cap(&self, _device: i32, _cap_bytes: Option<u64>) {}
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LiveAllocation {
    size: usize,
    token: u64,
}

#[derive(Default)]
struct State {
    budget_bytes: Option<u64>,
    live_bytes: u64,
    peak_bytes: u64,
    total_allocations: u64,
    total_bytes_allocated: u64,
    total_frees: u64,
    refused_allocations: u64,
    mismatched_frees: u64,
    live: HashMap<(i32, usize), LiveAllocation>,
}

#[cfg(any(test, all(feature = "llama", feature = "cuda")))]
static INSTALLED_CUDA_ALLOCATORS: OnceLock<Mutex<HashMap<i32, Arc<AllocatorBridge>>>> =
    OnceLock::new();

#[cfg(any(test, all(feature = "llama", feature = "cuda")))]
fn installed_cuda_allocators() -> &'static Mutex<HashMap<i32, Arc<AllocatorBridge>>> {
    INSTALLED_CUDA_ALLOCATORS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Process-local allocator bridge passed as `ggml_backend_cuda_allocator::ctx`.
pub struct AllocatorBridge {
    backend: Arc<dyn DeviceBackend>,
    state: Mutex<State>,
}

impl AllocatorBridge {
    /// Create a bridge backed by `backend` with an optional hard byte budget (`None` = unlimited
    /// at the bridge layer; `varena` still enforces physical/card limits).
    pub fn new(backend: Arc<dyn DeviceBackend>, budget_bytes: Option<u64>) -> Arc<Self> {
        Arc::new(Self {
            backend,
            state: Mutex::new(State {
                budget_bytes,
                ..State::default()
            }),
        })
    }

    /// Update the soft/hard budget limit (for example, when `Start.gpu_memory_limit` or
    /// `Start.display_limit` arrives from Engine).
    pub fn set_budget(&self, budget_bytes: Option<u64>) {
        let mut st = self.state.lock().expect("allocator lock poisoned");
        st.budget_bytes = budget_bytes.filter(|&b| b > 0);
    }

    /// Push a software VRAM cap (bytes) onto the underlying GPU allocator for `device`
    /// (`varena::GpuMemoryManager::set_vram_cap`), matching `cozy-runtime`'s hard VRAM ceiling.
    pub fn set_vram_cap(&self, device: i32, cap_bytes: Option<u64>) {
        self.backend
            .set_vram_cap(device, cap_bytes.filter(|&b| b > 0));
    }

    /// Return all idle, unpinned physical VRAM pages on `device` back to the CUDA driver.
    pub fn reclaim_idle(&self, device: i32) -> u64 {
        self.backend.reclaim_idle(device)
    }

    /// Query effective `(free_bytes, capacity_bytes)` available on `device`, clamping the
    /// underlying GPU allocator room to any explicit bridge `budget_bytes`.
    pub fn device_vram_room(&self, device: i32) -> Option<(u64, u64)> {
        let backend_room = self.backend.device_vram_room(device);
        let st = self.state.lock().expect("allocator lock poisoned");
        match (backend_room, st.budget_bytes) {
            (Some((free, cap)), Some(budget)) => {
                let budget_free = budget.saturating_sub(st.live_bytes);
                Some((free.min(budget_free), cap.min(budget)))
            }
            (Some(room), None) => Some(room),
            (None, Some(budget)) => Some((budget.saturating_sub(st.live_bytes), budget)),
            (None, None) => None,
        }
    }

    /// Current accounting snapshot.
    pub fn snapshot(&self) -> BudgetSnapshot {
        let st = self.state.lock().expect("allocator lock poisoned");
        BudgetSnapshot {
            budget_bytes: st.budget_bytes,
            live_bytes: st.live_bytes,
            peak_bytes: st.peak_bytes,
            active_allocations: st.live.len() as u64,
            total_allocations: st.total_allocations,
            total_bytes_allocated: st.total_bytes_allocated,
            total_frees: st.total_frees,
            refused_allocations: st.refused_allocations,
            mismatched_frees: st.mismatched_frees,
        }
    }

    /// Allocate `size` bytes on `device` through the underlying backend while enforcing budget.
    pub fn alloc(&self, device: i32, size: usize) -> Result<*mut c_void, AllocError> {
        if size == 0 {
            let mut st = self.state.lock().expect("allocator lock poisoned");
            st.refused_allocations += 1;
            return Err(AllocError::ZeroSize { device });
        }
        {
            let mut st = self.state.lock().expect("allocator lock poisoned");
            if let Some(limit) = st.budget_bytes {
                let next = st.live_bytes.saturating_add(size as u64);
                if next > limit {
                    st.refused_allocations += 1;
                    return Err(AllocError::Exhausted {
                        device,
                        requested: size,
                        available: limit.saturating_sub(st.live_bytes) as usize,
                    });
                }
            }
        }

        let (addr, token) = match self.backend.alloc_raw(device, size) {
            Ok(pair) => pair,
            Err(err) => {
                let mut st = self.state.lock().expect("allocator lock poisoned");
                st.refused_allocations += 1;
                return Err(err);
            }
        };

        if addr == 0 {
            let mut st = self.state.lock().expect("allocator lock poisoned");
            st.refused_allocations += 1;
            return Err(AllocError::Backend {
                device,
                message: "backend returned null address".into(),
            });
        }

        let mut st = self.state.lock().expect("allocator lock poisoned");
        if let Some(limit) = st.budget_bytes {
            let next = st.live_bytes.saturating_add(size as u64);
            if next > limit {
                st.refused_allocations += 1;
                let available = limit.saturating_sub(st.live_bytes) as usize;
                drop(st);
                self.backend.free_raw(device, addr, token, size);
                return Err(AllocError::Exhausted {
                    device,
                    requested: size,
                    available,
                });
            }
        }
        if let Some(prev) = st.live.insert((device, addr), LiveAllocation { size, token }) {
            st.live_bytes = st.live_bytes.saturating_sub(prev.size as u64);
        }
        st.live_bytes = st.live_bytes.saturating_add(size as u64);
        st.peak_bytes = st.peak_bytes.max(st.live_bytes);
        st.total_allocations += 1;
        st.total_bytes_allocated = st.total_bytes_allocated.saturating_add(size as u64);
        Ok(addr as *mut c_void)
    }

    /// Free a pointer previously returned by [`AllocatorBridge::alloc`].
    ///
    /// Null pointers are ignored (standard C `free(NULL)` semantics). Unknown, wrong-device, or
    /// double-freed pointers are counted in `mismatched_frees` and never passed to the backend.
    pub fn free(&self, device: i32, ptr: *mut c_void, size: usize) -> bool {
        if ptr.is_null() {
            return true;
        }
        let addr = ptr as usize;
        let record = {
            let mut st = self.state.lock().expect("allocator lock poisoned");
            match st.live.remove(&(device, addr)) {
                Some(rec) => {
                    if size != 0 && rec.size != size {
                        st.mismatched_frees += 1;
                    }
                    st.live_bytes = st.live_bytes.saturating_sub(rec.size as u64);
                    st.total_frees += 1;
                    Some(rec)
                }
                None => {
                    st.mismatched_frees += 1;
                    None
                }
            }
        };

        if let Some(rec) = record {
            self.backend.free_raw(device, addr, rec.token, rec.size);
            true
        } else {
            false
        }
    }

    /// Count live allocations currently tracked on `device`.
    pub fn active_allocations_on(&self, device: i32) -> u64 {
        let st = self.state.lock().expect("allocator lock poisoned");
        st.live.keys().filter(|&&(dev, _)| dev == device).count() as u64
    }

    /// Guarded uninstall helper: verifies `device` has zero active allocations while holding the
    /// bridge lock, then invokes `unregister(device)`.
    ///
    /// Refusing uninstall while allocations remain live prevents `ggml-cuda` from falling back to
    /// `cudaFree` on `varena`-owned device pointers.
    pub fn uninstall_with(
        &self,
        device: i32,
        unregister: impl FnOnce(i32),
    ) -> Result<(), AllocError> {
        let st = self.state.lock().expect("allocator lock poisoned");
        let active = st.live.keys().filter(|&&(dev, _)| dev == device).count() as u64;
        if active > 0 {
            return Err(AllocError::ActiveAllocations { device, active });
        }
        unregister(device);
        drop(st);
        Ok(())
    }

    /// Build the C-ABI `ggml_backend_cuda_allocator` descriptor pointing at `self`.
    ///
    /// The caller must keep `self` pinned/alive at the same address for as long as `ggml-cuda`
    /// holds the registered allocator (or call `ggml_backend_cuda_set_allocator(device, NULL)`
    /// before dropping `Arc<AllocatorBridge>`).
    pub fn as_ggml_allocator(self: &Arc<Self>) -> GgmlBackendCudaAllocator {
        GgmlBackendCudaAllocator {
            alloc: Some(cozy_varena_cuda_alloc),
            free: Some(cozy_varena_cuda_free),
            ctx: Arc::as_ptr(self) as *mut c_void,
        }
    }

    /// Register this bridge on `device` through `register` while retaining a strong `Arc` in the
    /// process-global registry so C callbacks never observe a dangling `ctx` pointer if the caller
    /// drops its `Arc` (including on panic unwind).
    #[cfg(any(test, all(feature = "llama", feature = "cuda")))]
    fn install_registered_with(
        self: &Arc<Self>,
        device: i32,
        register: impl FnOnce(i32, &GgmlBackendCudaAllocator),
    ) {
        let mut registry = installed_cuda_allocators()
            .lock()
            .expect("installed allocator registry lock poisoned");
        let alloc = self.as_ggml_allocator();
        // Hold `registry` across the C swap so concurrent installs/uninstalls on `device`
        // serialize and any prior bridge stays alive until `register` completes.
        register(device, &alloc);
        let prev = registry.insert(device, Arc::clone(self));
        drop(registry);
        drop(prev);
    }

    /// Guarded uninstall paired with [`Self::install_registered_with`]: verifies `device` has zero
    /// active allocations, invokes `unregister(device)`, and then removes and drops the retained
    /// `Arc` for `device`.
    #[cfg(any(test, all(feature = "llama", feature = "cuda")))]
    fn uninstall_registered_with(
        &self,
        device: i32,
        unregister: impl FnOnce(i32),
    ) -> Result<(), AllocError> {
        let mut registry = installed_cuda_allocators()
            .lock()
            .expect("installed allocator registry lock poisoned");
        if let Some(installed) = registry.get(&device)
            && !std::ptr::eq(Arc::as_ptr(installed), self as *const Self)
        {
            return Ok(());
        }
        self.uninstall_with(device, unregister)?;
        let removed = registry.remove(&device);
        drop(registry);
        drop(removed);
        Ok(())
    }

    /// Register this bridge on `device` with patched `ggml-cuda`.
    ///
    /// Retains a strong `Arc<AllocatorBridge>` in a process-global registry keyed by `device`
    /// until [`Self::uninstall_from_ggml_cuda`] succeeds (or another bridge replaces it on the same
    /// device), ensuring `ggml-cuda` callbacks never dereference a dangling `ctx` pointer even if
    /// the caller drops its `Arc` or unwinds on panic.
    #[cfg(all(feature = "llama", feature = "cuda"))]
    pub fn install_on_ggml_cuda(self: &Arc<Self>, device: i32) {
        self.install_registered_with(device, |dev, alloc| {
            // SAFETY: `alloc` holds valid C-ABI function pointers and `ctx` points to `self`,
            // which `install_registered_with` retains via a strong `Arc` in the process-global
            // registry until `uninstall_from_ggml_cuda` or replacement completes.
            unsafe {
                crate::ffi::ggml_backend_cuda_set_allocator(dev as c_int, alloc);
            }
        });
    }

    /// Unregister the external allocator on `device` (reverting `ggml-cuda` to `cudaMalloc`) and
    /// release the strong `Arc` retained by [`Self::install_on_ggml_cuda`].
    ///
    /// Refuses with [`AllocError::ActiveAllocations`] if any allocations on `device` are still
    /// live, preventing `ggml-cuda` from later calling `cudaFree` on `varena`-owned pointers.
    #[cfg(all(feature = "llama", feature = "cuda"))]
    pub fn uninstall_from_ggml_cuda(&self, device: i32) -> Result<(), AllocError> {
        self.uninstall_registered_with(device, |dev| {
            // SAFETY: Zero allocations remain live on `dev`; passing NULL resets `ggml-cuda` to
            // default allocation per the patch contract before the retained `Arc` is dropped.
            unsafe {
                crate::ffi::ggml_backend_cuda_set_allocator(dev as c_int, std::ptr::null());
            }
        })
    }
}

/// `extern "C"` alloc callback registered via `ggml_backend_cuda_set_allocator`.
///
/// Never unwinds across the C ABI boundary; returns NULL on error or budget exhaustion.
///
/// # Safety
/// `ctx` must be null or a valid pointer obtained from `Arc::as_ptr(&AllocatorBridge)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cozy_varena_cuda_alloc(
    ctx: *mut c_void,
    device: c_int,
    size: usize,
) -> *mut c_void {
    if ctx.is_null() {
        return std::ptr::null_mut();
    }
    let result = std::panic::catch_unwind(|| {
        // SAFETY: Caller guarantees `ctx` points to a live `AllocatorBridge`.
        let bridge = unsafe { &*(ctx as *const AllocatorBridge) };
        bridge.alloc(device, size).unwrap_or(std::ptr::null_mut())
    });
    result.unwrap_or(std::ptr::null_mut())
}

/// `extern "C"` free callback registered via `ggml_backend_cuda_set_allocator`.
///
/// Never unwinds across the C ABI boundary.
///
/// # Safety
/// `ctx` must be null or a valid pointer obtained from `Arc::as_ptr(&AllocatorBridge)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cozy_varena_cuda_free(
    ctx: *mut c_void,
    device: c_int,
    ptr: *mut c_void,
    size: usize,
) {
    if ctx.is_null() || ptr.is_null() {
        return;
    }
    let _ = std::panic::catch_unwind(|| {
        // SAFETY: Caller guarantees `ctx` points to a live `AllocatorBridge`.
        let bridge = unsafe { &*(ctx as *const AllocatorBridge) };
        let _ = bridge.free(device, ptr, size);
    });
}

// --------------------------------------------------------------------------- CPU accounting backend

/// Deterministic address-range accounting backend (no GPU required).
///
/// Issues non-overlapping 256-byte-aligned synthetic addresses for CPU-only verification of the
/// `extern "C"` ABI table, budget limits, peak tracking, and free invariants. It never claims to
/// execute GPU kernels; live CUDA execution uses [`VarenaBackend`] under `--features cuda`.
pub struct AccountingBackend {
    next_addr: Mutex<usize>,
    next_token: Mutex<u64>,
}

impl Default for AccountingBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl AccountingBackend {
    pub fn new() -> Self {
        Self {
            // Start at a non-null 256-byte aligned base address.
            next_addr: Mutex::new(0x1000_0000),
            next_token: Mutex::new(1),
        }
    }
}

impl DeviceBackend for AccountingBackend {
    fn alloc_raw(&self, _device: i32, size: usize) -> Result<(usize, u64), AllocError> {
        let aligned = size.next_multiple_of(256).max(256);
        let mut cursor = self.next_addr.lock().expect("cursor lock poisoned");
        let addr = *cursor;
        *cursor = cursor.saturating_add(aligned);
        let mut tok = self.next_token.lock().expect("token lock poisoned");
        let token = *tok;
        *tok += 1;
        Ok((addr, token))
    }

    fn free_raw(&self, _device: i32, _addr: usize, _token: u64, _size: usize) {}
}

// --------------------------------------------------------------------------- live varena backend

/// Live `varena` backend (`--features cuda`), delegating `ggml-cuda` allocations directly to
/// `varena::working::alloc` on an explicit non-default CUDA stream.
#[cfg(feature = "cuda")]
pub struct VarenaBackend {
    devices: Mutex<HashMap<i32, VarenaDeviceState>>,
    allocations: Mutex<HashMap<u64, VarenaAllocation>>,
    next_token: Mutex<u64>,
}

#[cfg(feature = "cuda")]
struct VarenaAllocation {
    device: i32,
    ptr: u64,
    stream: u64,
}

#[cfg(feature = "cuda")]
struct OwnedCudaStream {
    cu_device: i32,
    raw: usize,
    stream_sync: unsafe extern "system" fn(*mut c_void) -> i32,
    stream_destroy: unsafe extern "system" fn(*mut c_void) -> i32,
    primary_ctx_release: unsafe extern "system" fn(i32) -> i32,
}

#[cfg(feature = "cuda")]
impl OwnedCudaStream {
    fn create(device: i32) -> Result<Self, AllocError> {
        type CuInit = unsafe extern "system" fn(u32) -> i32;
        type CuDeviceGet = unsafe extern "system" fn(*mut i32, i32) -> i32;
        type CuPrimaryCtxRetain = unsafe extern "system" fn(*mut *mut c_void, i32) -> i32;
        type CuPrimaryCtxRelease = unsafe extern "system" fn(i32) -> i32;
        type CuCtxPush = unsafe extern "system" fn(*mut c_void) -> i32;
        type CuCtxPop = unsafe extern "system" fn(*mut *mut c_void) -> i32;
        type CuStreamCreate = unsafe extern "system" fn(*mut *mut c_void, u32) -> i32;
        type CuStreamOp = unsafe extern "system" fn(*mut c_void) -> i32;

        let err = |msg: String| AllocError::Backend {
            device,
            message: msg,
        };
        let check = |op: &str, code: i32| {
            if code == 0 {
                Ok(())
            } else {
                Err(err(format!("{op} failed with CUDA driver error {code}")))
            }
        };

        let lib_name = if cfg!(windows) {
            "nvcuda.dll"
        } else {
            "libcuda.so.1"
        };
        // SAFETY: Load the vendor CUDA driver library; leaked below so CUDA exit handlers stay safe.
        let lib = unsafe { libloading::Library::new(lib_name) }
            .map_err(|e| err(format!("load {lib_name}: {e}")))?;

        macro_rules! sym {
            ($name:literal, $ty:ty) => {{
                // SAFETY: Each symbol matches the documented CUDA Driver API signature.
                unsafe { lib.get::<$ty>(concat!($name, "\0").as_bytes()) }
                    .map(|s| *s)
                    .map_err(|e| err(format!("resolve {}: {e}", $name)))?
            }};
        }

        let cu_init = sym!("cuInit", CuInit);
        let cu_device_get = sym!("cuDeviceGet", CuDeviceGet);
        let cu_retain = sym!("cuDevicePrimaryCtxRetain", CuPrimaryCtxRetain);
        let cu_release = sym!("cuDevicePrimaryCtxRelease_v2", CuPrimaryCtxRelease);
        let cu_push = sym!("cuCtxPushCurrent_v2", CuCtxPush);
        let cu_pop = sym!("cuCtxPopCurrent_v2", CuCtxPop);
        let cu_stream_create = sym!("cuStreamCreate", CuStreamCreate);
        let cu_stream_sync = sym!("cuStreamSynchronize", CuStreamOp);
        let cu_stream_destroy = sym!("cuStreamDestroy_v2", CuStreamOp);

        // CUDA registers process exit handlers; unloading the driver library after init is unsafe.
        std::mem::forget(lib);

        // SAFETY: Zero flags per CUDA Driver API `cuInit(0)`.
        check("cuInit", unsafe { cu_init(0) })?;
        let mut cu_device = 0i32;
        // SAFETY: Valid output pointer and device ordinal.
        check("cuDeviceGet", unsafe { cu_device_get(&mut cu_device, device) })?;
        let mut ctx = std::ptr::null_mut();
        // SAFETY: Retains the device's primary context; released on error or teardown.
        check("cuDevicePrimaryCtxRetain", unsafe {
            cu_retain(&mut ctx, cu_device)
        })?;
        // SAFETY: Push the retained primary context to create a stream on it.
        if let Err(e) = check("cuCtxPushCurrent_v2", unsafe { cu_push(ctx) }) {
            // SAFETY: Roll back the retained primary context on push failure.
            let _ = unsafe { cu_release(cu_device) };
            return Err(e);
        }

        let mut raw_stream = std::ptr::null_mut();
        // CU_STREAM_NON_BLOCKING = 1 (never 0/1/2 default/legacy/per-thread stream).
        // SAFETY: Primary context is current on this thread; `raw_stream` is a valid out pointer.
        let create_res = check("cuStreamCreate", unsafe {
            cu_stream_create(&mut raw_stream, 1)
        });
        let mut popped = std::ptr::null_mut();
        // SAFETY: Restore the caller's CUDA context stack regardless of stream creation outcome.
        let _ = unsafe { cu_pop(&mut popped) };

        if let Err(e) = create_res {
            // SAFETY: Roll back primary context retain on stream creation failure.
            let _ = unsafe { cu_release(cu_device) };
            return Err(e);
        }
        if raw_stream.is_null() {
            // SAFETY: Roll back primary context retain if driver returned NULL stream.
            let _ = unsafe { cu_release(cu_device) };
            return Err(err("cuStreamCreate returned null stream".into()));
        }

        Ok(Self {
            cu_device,
            raw: raw_stream as usize,
            stream_sync: cu_stream_sync,
            stream_destroy: cu_stream_destroy,
            primary_ctx_release: cu_release,
        })
    }

    fn raw_u64(&self) -> u64 {
        self.raw as u64
    }

    fn close(self) {
        let stream_ptr = self.raw as *mut c_void;
        // SAFETY: Caller verified all varena handles/retirements referencing this stream drained.
        unsafe {
            let _ = (self.stream_sync)(stream_ptr);
            let _ = (self.stream_destroy)(stream_ptr);
            let _ = (self.primary_ctx_release)(self.cu_device);
        }
    }
}

#[cfg(feature = "cuda")]
struct VarenaDeviceState {
    raw_stream: u64,
    owned_stream: Option<OwnedCudaStream>,
}

#[cfg(feature = "cuda")]
fn open_varena_device(device: i32) -> Result<Arc<varena::GpuMemoryManager>, AllocError> {
    if device < 0 {
        return Err(AllocError::Backend {
            device,
            message: "device must be nonnegative".into(),
        });
    }
    let mgr = varena::GpuMemoryManager::open(device).map_err(|e| AllocError::Backend {
        device,
        message: e.to_string(),
    })?;
    mgr.set_shared(true);
    Ok(mgr)
}

#[cfg(feature = "cuda")]
impl VarenaBackend {
    /// Open `device` in `varena` and create a dedicated non-blocking CUDA stream owned by this
    /// backend (zero Python, zero CUDA SDK headers).
    pub fn open_device_auto(device: i32) -> Result<Self, AllocError> {
        let owned = OwnedCudaStream::create(device)?;
        let raw_stream = owned.raw_u64();
        if let Err(e) = open_varena_device(device) {
            owned.close();
            return Err(e);
        }
        let mut devices = HashMap::new();
        devices.insert(
            device,
            VarenaDeviceState {
                raw_stream,
                owned_stream: Some(owned),
            },
        );
        Ok(Self {
            devices: Mutex::new(devices),
            allocations: Mutex::new(HashMap::new()),
            next_token: Mutex::new(1),
        })
    }

    /// Register an open `varena` GPU handle with its explicit CUDA stream (never 0/1/2).
    ///
    /// # Safety
    /// `raw_stream` must be a live, non-default `CUstream` belonging to `device`'s primary CUDA
    /// context and outliving all allocations made through this backend.
    pub unsafe fn open_device(device: i32, raw_stream: u64) -> Result<Self, AllocError> {
        if raw_stream <= 2 {
            return Err(AllocError::Backend {
                device,
                message: "use an explicit CUDA stream handle, not a default-stream sentinel".into(),
            });
        }
        open_varena_device(device)?;
        let mut devices = HashMap::new();
        devices.insert(
            device,
            VarenaDeviceState {
                raw_stream,
                owned_stream: None,
            },
        );
        Ok(Self {
            devices: Mutex::new(devices),
            allocations: Mutex::new(HashMap::new()),
            next_token: Mutex::new(1),
        })
    }

    fn ensure_device_open(&self, device: i32) -> Result<u64, AllocError> {
        let devs = self.devices.lock().expect("devices lock poisoned");
        devs.get(&device)
            .map(|state| state.raw_stream)
            .ok_or_else(|| AllocError::Backend {
                device,
                message: "device not opened in VarenaBackend".into(),
            })
    }

    /// Query `varena::GpuMemoryManager` stats on `device` (`LEGACY(cr-401)`).
    pub fn stats(&self, device: i32) -> Result<varena::Stats, AllocError> {
        let _ = self.ensure_device_open(device)?;
        let mgr = varena::GpuMemoryManager::open(device).map_err(|e| AllocError::Backend {
            device,
            message: e.to_string(),
        })?;
        Ok(mgr.stats())
    }

    /// Snapshot `GpuMemoryManager` stats on `device` as structured JSON for telemetry.
    pub fn telemetry_json(&self, device: i32) -> Option<serde_json::Value> {
        let mgr = varena::GpuMemoryManager::open(device).ok()?;
        let stats = mgr.stats();
        let pool = mgr.persistent_stats();
        Some(serde_json::json!({
            "device": device,
            "room": {
                "capacity": stats.usable_capacity_bytes as u64,
                "working_live": pool.live_bytes as u64,
                "pinned": stats.pinned_bytes as u64,
                "weights_resident": stats.weight_resident_bytes as u64,
                "free": stats.free_bytes as u64,
            },
            "stats": {
                "weights_resident": stats.weight_resident_bytes as u64,
                "working_live": pool.live_bytes as u64,
                "working_mapped": pool.mapped_bytes as u64,
                "working_pending": pool.pending_fence_bytes as u64,
                "working_free": stats.free_bytes as u64,
            }
        }))
    }
}

#[cfg(feature = "cuda")]
impl Drop for VarenaBackend {
    fn drop(&mut self) {
        // 1. Free all live persistent allocations first and reclaim completed slabs.
        let mut devices_touched = std::collections::BTreeSet::new();
        if let Ok(mut allocs) = self.allocations.lock() {
            for (_, alloc) in allocs.drain() {
                if let Ok(mgr) = varena::GpuMemoryManager::open(alloc.device) {
                    let _ = mgr.free_persistent(alloc.ptr, alloc.stream);
                    devices_touched.insert(alloc.device);
                }
            }
        }
        for dev in devices_touched {
            if let Ok(mgr) = varena::GpuMemoryManager::open(dev) {
                let _ = mgr.reclaim(usize::MAX);
            }
        }
        // 2. Close owned CUDA streams after pending fences have been synchronized.
        if let Ok(mut devs) = self.devices.lock() {
            for (_, mut st) in devs.drain() {
                if let Some(owned) = st.owned_stream.take() {
                    owned.close();
                }
            }
        }
    }
}

#[cfg(feature = "cuda")]
impl DeviceBackend for VarenaBackend {
    fn alloc_raw(&self, device: i32, size: usize) -> Result<(usize, u64), AllocError> {
        let raw_stream = self.ensure_device_open(device)?;
        let mgr = varena::GpuMemoryManager::open(device).map_err(|e| AllocError::Backend {
            device,
            message: e.to_string(),
        })?;
        let ptr = mgr.alloc_persistent(size, raw_stream).map_err(|e| match e {
            varena::Error::OutOfMemory { .. }
            | varena::Error::CaptureMap { .. }
            | varena::Error::Exhausted { .. } => AllocError::Exhausted {
                device,
                requested: size,
                available: 0,
            },
            // Foreign-process pressure on a shared GPU is a typed wait signal, NEVER an OOM (`var-048`).
            fp @ varena::Error::ForeignMemoryPressure { .. } => AllocError::Backend {
                device,
                message: fp.to_string(),
            },
            other => AllocError::Backend {
                device,
                message: other.to_string(),
            },
        })?;
        let mut tok = self.next_token.lock().expect("token lock poisoned");
        let token = *tok;
        *tok += 1;
        self.allocations
            .lock()
            .expect("allocations lock poisoned")
            .insert(
                token,
                VarenaAllocation {
                    device,
                    ptr,
                    stream: raw_stream,
                },
            );
        Ok((ptr as usize, token))
    }

    fn free_raw(&self, _device: i32, _addr: usize, token: u64, _size: usize) {
        if let Some(alloc) = self
            .allocations
            .lock()
            .expect("allocations lock poisoned")
            .remove(&token)
            && let Ok(mgr) = varena::GpuMemoryManager::open(alloc.device)
        {
            let _ = mgr.free_persistent(alloc.ptr, alloc.stream);
        }
    }

    fn reclaim_idle(&self, device: i32) -> u64 {
        if self.ensure_device_open(device).is_ok()
            && let Ok(mgr) = varena::GpuMemoryManager::open(device)
        {
            mgr.reclaim(usize::MAX).map_or(0, |r| r.reclaimed_bytes as u64)
        } else {
            0
        }
    }

    fn device_vram_room(&self, device: i32) -> Option<(u64, u64)> {
        let st = self.stats(device).ok()?;
        Some((st.free_bytes as u64, st.usable_capacity_bytes as u64))
    }

    fn set_vram_cap(&self, device: i32, cap_bytes: Option<u64>) {
        if self.ensure_device_open(device).is_ok()
            && let Ok(mgr) = varena::GpuMemoryManager::open(device)
        {
            mgr.set_vram_cap(cap_bytes.and_then(|c| usize::try_from(c).ok()));
        }
    }
}

// --------------------------------------------------------------------------- pinned host-RAM cache backing

/// Default fraction (`70%`) of host RAM budget allocated to `cozy-llama`'s pinned host-RAM weight
/// cache.
///
/// Sized dynamically from actual host RAM with no arbitrary hardcoded GiB ceiling and sharing the
/// live `varena::ledger::host::admission` pool with `cozy-runtime` (every allocation remains
/// strictly gated by [`host_ram_budget_and_admission`]'s real OS/cgroup reserve), so 64 GiB hosts
/// keep `qwen3-vl-32b` (~33 GiB) pinned when `cozy-runtime` hasn't pinned anything, while
/// large-RAM pods (e.g. 180–256+ GiB H100 hosts) hold both `minimax-h3-image-pe` and
/// `qwen3-vl-32b` TE simultaneously in pinned RAM for ~2–3 s PCIe reloads.
pub const LLM_PINNED_HOST_BUDGET_NUM: u64 = 70;
pub const LLM_PINNED_HOST_BUDGET_DEN: u64 = 100;

/// Conservative fallback cap when total host RAM cannot be queried from the OS (`12 GiB`).
const FALLBACK_LLM_PINNED_HOST_BUDGET_BYTES: usize = 12 * 1024 * 1024 * 1024;

/// Query `(host_budget_total_bytes, live_admission_bytes)` directly from
/// `varena::ledger::host::{budget, admission}`.
///
/// Returns `(None, i64::MAX)` when host memory figures are unreadable.
pub fn host_ram_budget_and_admission() -> (Option<u64>, i64) {
    let now = varena::ledger::host::budget();
    if now.total <= 0 {
        return (None, i64::MAX);
    }
    let admission = varena::ledger::host::admission(&now);
    (u64::try_from(now.total).ok(), admission)
}

/// Pure check whether live host-RAM `admission_bytes` (which already excludes the OS/cgroup
/// reserve from [`host_ram_budget_and_admission`]) permits pinning `bytes`.
#[inline]
pub fn host_admission_allows_pin(admission_bytes: i64, bytes: usize) -> bool {
    if bytes == 0 {
        return true;
    }
    if admission_bytes == i64::MAX {
        return true;
    }
    if admission_bytes <= 0 {
        return false;
    }
    (admission_bytes as u64) >= (bytes as u64)
}

/// Extra host-RAM headroom (`2 GiB`, on top of [`host_ram_budget_and_admission`]'s OS/cgroup
/// reserve) required before caching CPU-resident PLE / Engram tables in pageable `Vec<u8>`
/// alongside [`crate::loader::PinnedModelWeights`].
pub const PLE_PAGEABLE_HOST_HEADROOM_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Pure check whether live host-RAM `admission_bytes` has enough headroom to cache `ple_bytes`
/// of CPU-resident PLE / Engram tables (`per_layer_token_embd.*`, `engram_embd.*`) in normal
/// pageable `Vec<u8>` (never `cuMemHostAlloc`-pinned) alongside `pinned_bytes`.
///
/// Accounts for `2 * ple_bytes` so both the pageable cache copy and `llama.cpp`'s live CPU
/// tensor buffer fit simultaneously with [`PLE_PAGEABLE_HOST_HEADROOM_BYTES`] to spare.
/// Returns `false` when `admission_bytes == i64::MAX` (unreadable host RAM) so huge multi-GiB
/// pageable allocations are never attempted blindly.
#[inline]
pub fn host_admission_allows_pageable_ple(
    admission_bytes: i64,
    pinned_bytes: usize,
    ple_bytes: u64,
) -> bool {
    if ple_bytes == 0 || admission_bytes <= 0 || admission_bytes == i64::MAX {
        return false;
    }
    let required = (pinned_bytes as u64)
        .saturating_add(ple_bytes.saturating_mul(2))
        .saturating_add(PLE_PAGEABLE_HOST_HEADROOM_BYTES);
    (admission_bytes as u64) >= required
}

/// Query live host-RAM admission and return `true` iff pinning `bytes` fits within
/// [`host_ram_budget_and_admission`]'s live headroom.
#[inline]
pub fn live_host_admission_allows_pin(bytes: usize) -> bool {
    let (_, admission) = host_ram_budget_and_admission();
    host_admission_allows_pin(admission, bytes)
}

/// Compute the default pinned host-RAM weight cache budget for `cozy-llama`:
/// 1. When `host_ram_bytes` is known, size dynamically as `70%` of `host_ram_bytes` with
///    no arbitrary fixed GiB ceiling (every allocation is strictly gated by
///    [`host_ram_budget_and_admission`]'s real OS/cgroup reserve).
/// 2. Otherwise, fall back conservatively to `12 GiB`.
pub fn compute_default_llm_pinned_host_budget_bytes(host_ram_bytes: Option<u64>) -> usize {
    match host_ram_bytes {
        Some(total) => {
            let share = (u128::from(total) * u128::from(LLM_PINNED_HOST_BUDGET_NUM))
                / u128::from(LLM_PINNED_HOST_BUDGET_DEN);
            usize::try_from(share).unwrap_or(usize::MAX)
        }
        None => FALLBACK_LLM_PINNED_HOST_BUDGET_BYTES,
    }
}

/// Compute `cozy-llama`'s pinned host-RAM cache budget from live host memory.
pub fn default_llm_pinned_host_budget_bytes() -> usize {
    let (host_total, _) = host_ram_budget_and_admission();
    compute_default_llm_pinned_host_budget_bytes(host_total)
}

#[cfg(feature = "cuda")]
mod cuda_host_alloc {
    use std::collections::HashMap;
    use std::ffi::{c_int, c_uint, c_void};
    use std::sync::{Mutex, OnceLock};

    /// `CU_MEMHOSTALLOC_PORTABLE`: portable page-locked host memory accessible across all CUDA
    /// contexts and streams.
    const CU_MEMHOSTALLOC_PORTABLE: c_uint = 0x1;
    /// `CU_STREAM_NON_BLOCKING`: non-blocking CUDA stream independent of the legacy default stream.
    const CU_STREAM_NON_BLOCKING: c_uint = 0x1;

    type FnCuInit = unsafe extern "system" fn(c_uint) -> c_int;
    type FnCuDeviceGet = unsafe extern "system" fn(*mut c_int, c_int) -> c_int;
    type FnCuPrimaryCtxRetain = unsafe extern "system" fn(*mut *mut c_void, c_int) -> c_int;
    type FnCuCtxGetCurrent = unsafe extern "system" fn(*mut *mut c_void) -> c_int;
    type FnCuCtxPushCurrent = unsafe extern "system" fn(*mut c_void) -> c_int;
    type FnCuCtxPopCurrent = unsafe extern "system" fn(*mut *mut c_void) -> c_int;
    type FnCuMemHostAlloc = unsafe extern "system" fn(*mut *mut c_void, usize, c_uint) -> c_int;
    type FnCuMemFreeHost = unsafe extern "system" fn(*mut c_void) -> c_int;
    type FnCuStreamCreate = unsafe extern "system" fn(*mut *mut c_void, c_uint) -> c_int;
    type FnCuStreamOp = unsafe extern "system" fn(*mut c_void) -> c_int;
    type FnCuMemcpyHtoDAsync =
        unsafe extern "system" fn(u64, *const c_void, usize, *mut c_void) -> c_int;

    struct CudaHostAllocApi {
        device_get: FnCuDeviceGet,
        primary_ctx_retain: FnCuPrimaryCtxRetain,
        ctx_get_current: FnCuCtxGetCurrent,
        ctx_push_current: FnCuCtxPushCurrent,
        ctx_pop_current: FnCuCtxPopCurrent,
        mem_host_alloc: FnCuMemHostAlloc,
        mem_free_host: FnCuMemFreeHost,
        stream_create: FnCuStreamCreate,
        stream_sync: FnCuStreamOp,
        stream_destroy: FnCuStreamOp,
        memcpy_htod_async: FnCuMemcpyHtoDAsync,
        retained_ctx: Mutex<HashMap<i32, usize>>,
    }

    static API: OnceLock<Option<CudaHostAllocApi>> = OnceLock::new();

    fn api() -> Option<&'static CudaHostAllocApi> {
        API.get_or_init(|| {
            let lib_name = if cfg!(windows) {
                "nvcuda.dll"
            } else {
                "libcuda.so.1"
            };
            // SAFETY: Load the vendor CUDA driver library once; leaked below so CUDA exit handlers
            // remain valid for the process lifetime (matching `varena/src/cuda.rs`).
            let lib = unsafe { libloading::Library::new(lib_name) }.ok()?;
            macro_rules! sym {
                ($name:literal, $ty:ty) => {{
                    // SAFETY: Each symbol name and signature matches NVIDIA's CUDA Driver API.
                    *unsafe { lib.get::<$ty>(concat!($name, "\0").as_bytes()) }.ok()?
                }};
            }
            let cu_init = sym!("cuInit", FnCuInit);
            let loaded = CudaHostAllocApi {
                device_get: sym!("cuDeviceGet", FnCuDeviceGet),
                primary_ctx_retain: sym!("cuDevicePrimaryCtxRetain", FnCuPrimaryCtxRetain),
                ctx_get_current: sym!("cuCtxGetCurrent", FnCuCtxGetCurrent),
                ctx_push_current: sym!("cuCtxPushCurrent_v2", FnCuCtxPushCurrent),
                ctx_pop_current: sym!("cuCtxPopCurrent_v2", FnCuCtxPopCurrent),
                mem_host_alloc: sym!("cuMemHostAlloc", FnCuMemHostAlloc),
                mem_free_host: sym!("cuMemFreeHost", FnCuMemFreeHost),
                stream_create: sym!("cuStreamCreate", FnCuStreamCreate),
                stream_sync: sym!("cuStreamSynchronize", FnCuStreamOp),
                stream_destroy: sym!("cuStreamDestroy_v2", FnCuStreamOp),
                memcpy_htod_async: sym!("cuMemcpyHtoDAsync_v2", FnCuMemcpyHtoDAsync),
                retained_ctx: Mutex::new(HashMap::new()),
            };
            // CUDA registers process exit handlers; unloading the driver library after init is unsafe.
            std::mem::forget(lib);
            // SAFETY: `cuInit(0)` initializes the CUDA driver once per process.
            if unsafe { cu_init(0) } != 0 {
                return None;
            }
            Some(loaded)
        })
        .as_ref()
    }

    impl CudaHostAllocApi {
        fn ensure_retained_ctx(&self, device: i32) -> Option<*mut c_void> {
            let mut guard = self.retained_ctx.lock().ok()?;
            if let Some(&ctx) = guard.get(&device)
                && ctx != 0
            {
                return Some(ctx as *mut c_void);
            }
            let mut cu_dev: c_int = 0;
            // SAFETY: Valid local out-pointer for `cuDeviceGet`.
            if unsafe { (self.device_get)(&mut cu_dev, device) } != 0 {
                return None;
            }
            let mut ctx: *mut c_void = std::ptr::null_mut();
            // SAFETY: Retaining each device's primary context at most once for the process
            // lifetime ensures `cuMemHostAlloc` / `cuMemFreeHost` always have a valid CUDA context
            // on any thread without leaking repeated retain counts across multi-GPU devices.
            if unsafe { (self.primary_ctx_retain)(&mut ctx, cu_dev) } != 0 || ctx.is_null() {
                return None;
            }
            guard.insert(device, ctx as usize);
            Some(ctx)
        }
    }

    pub(super) fn try_alloc_pinned(bytes: usize, device: i32) -> Option<*mut u8> {
        let api = api()?;
        let mut current: *mut c_void = std::ptr::null_mut();
        // SAFETY: Valid local out-pointer for `cuCtxGetCurrent`.
        let has_ctx = unsafe { (api.ctx_get_current)(&mut current) } == 0 && !current.is_null();
        let mut pushed = false;
        if !has_ctx {
            let ctx = api.ensure_retained_ctx(device)?;
            // SAFETY: `ctx` is a live retained primary context for `device`.
            if unsafe { (api.ctx_push_current)(ctx) } != 0 {
                return None;
            }
            pushed = true;
        }

        let mut ptr: *mut c_void = std::ptr::null_mut();
        // SAFETY: A valid CUDA context is current on this thread and `ptr` is a valid out-pointer.
        let status = unsafe { (api.mem_host_alloc)(&mut ptr, bytes, CU_MEMHOSTALLOC_PORTABLE) };

        if pushed {
            let mut popped: *mut c_void = std::ptr::null_mut();
            // SAFETY: Balances the `cuCtxPushCurrent_v2` call above on this thread.
            let _ = unsafe { (api.ctx_pop_current)(&mut popped) };
        }

        if status != 0 || ptr.is_null() {
            return None;
        }
        Some(ptr.cast::<u8>())
    }

    /// Free a `cuMemHostAlloc` allocation on ANY thread by ensuring a valid CUDA context is
    /// current before invoking `cuMemFreeHost` (avoiding `CUDA_ERROR_INVALID_CONTEXT` = 201 leaks
    /// when `Drop` runs on non-CUDA RPC, eviction, or shutdown threads).
    pub(super) unsafe fn free_pinned(ptr: *mut u8, device: i32) {
        if ptr.is_null() {
            return;
        }
        let Some(api) = api() else {
            tracing::error!(
                device,
                "CUDA driver API unavailable during cuMemFreeHost; pinned host memory leaked"
            );
            return;
        };
        let mut current: *mut c_void = std::ptr::null_mut();
        // SAFETY: Valid local out-pointer for `cuCtxGetCurrent`.
        let has_ctx = unsafe { (api.ctx_get_current)(&mut current) } == 0 && !current.is_null();
        let mut pushed = false;
        if !has_ctx {
            if let Some(ctx) = api.ensure_retained_ctx(device) {
                // SAFETY: `ctx` is a live retained primary context for `device`.
                if unsafe { (api.ctx_push_current)(ctx) } == 0 {
                    pushed = true;
                }
            }
        }

        // SAFETY: Caller transfers exclusive ownership of `ptr` allocated by `cuMemHostAlloc`,
        // and a valid CUDA context has been ensured on this thread when available.
        let status = unsafe { (api.mem_free_host)(ptr.cast()) };

        if pushed {
            let mut popped: *mut c_void = std::ptr::null_mut();
            // SAFETY: Balances the `cuCtxPushCurrent_v2` call above on this thread.
            let _ = unsafe { (api.ctx_pop_current)(&mut popped) };
        }

        if status != 0 {
            tracing::error!(
                device,
                status,
                "cuMemFreeHost failed; pinned host memory may be leaked"
            );
        }
    }

    /// Execute `f` with `device`'s retained primary CUDA context current on this thread, pushing
    /// and popping the context only when the thread's current context differs from `device`.
    fn with_device_ctx<R>(api: &CudaHostAllocApi, device: i32, f: impl FnOnce() -> R) -> Option<R> {
        let target = api.ensure_retained_ctx(device)?;
        let mut current: *mut c_void = std::ptr::null_mut();
        // SAFETY: Valid local out-pointer for `cuCtxGetCurrent`.
        let same_ctx = unsafe { (api.ctx_get_current)(&mut current) } == 0 && current == target;
        let mut pushed = false;
        if !same_ctx {
            // SAFETY: `target` is a live retained primary context for `device`.
            if unsafe { (api.ctx_push_current)(target) } != 0 {
                return None;
            }
            pushed = true;
        }
        let out = f();
        if pushed {
            let mut popped: *mut c_void = std::ptr::null_mut();
            // SAFETY: Balances the `cuCtxPushCurrent_v2` call above on this thread.
            let _ = unsafe { (api.ctx_pop_current)(&mut popped) };
        }
        Some(out)
    }

    pub(super) fn try_create_stream(device: i32) -> Option<usize> {
        let api = api()?;
        with_device_ctx(api, device, || {
            let mut raw_stream: *mut c_void = std::ptr::null_mut();
            // SAFETY: `device`'s primary CUDA context is current and `raw_stream` is a valid out-pointer.
            let status = unsafe { (api.stream_create)(&mut raw_stream, CU_STREAM_NON_BLOCKING) };
            if status == 0 && !raw_stream.is_null() {
                Some(raw_stream as usize)
            } else {
                None
            }
        })?
    }

    pub(super) unsafe fn memcpy_htod_async(
        device: i32,
        stream: usize,
        dst_dev_ptr: u64,
        src_host_ptr: *const c_void,
        bytes: usize,
    ) -> Result<(), c_int> {
        let Some(api) = api() else {
            return Err(-1);
        };
        with_device_ctx(api, device, || {
            // SAFETY: Caller guarantees `dst_dev_ptr` is valid device memory on `device` for
            // `bytes`, `src_host_ptr` is readable host memory outliving stream sync, and `stream`
            // is a live `CUstream` created on `device`'s primary context.
            let status = unsafe {
                (api.memcpy_htod_async)(dst_dev_ptr, src_host_ptr, bytes, stream as *mut c_void)
            };
            if status == 0 { Ok(()) } else { Err(status) }
        })
        .unwrap_or(Err(-1))
    }

    pub(super) fn stream_synchronize(device: i32, stream: usize) -> Result<(), c_int> {
        let Some(api) = api() else {
            return Err(-1);
        };
        with_device_ctx(api, device, || {
            // SAFETY: `stream` is a live `CUstream` on `device`'s primary context.
            let status = unsafe { (api.stream_sync)(stream as *mut c_void) };
            if status == 0 { Ok(()) } else { Err(status) }
        })
        .unwrap_or(Err(-1))
    }

    pub(super) unsafe fn stream_destroy(device: i32, stream: usize) {
        if stream == 0 {
            return;
        }
        let Some(api) = api() else {
            return;
        };
        let _ = with_device_ctx(api, device, || {
            // SAFETY: Caller synchronized `stream` and destroys it at most once.
            let _ = unsafe { (api.stream_destroy)(stream as *mut c_void) };
        });
    }
}

#[cfg(all(feature = "cuda", unix))]
fn parallel_pread_exact_uninit(
    file: &std::fs::File,
    start_offset: u64,
    dst: &mut [std::mem::MaybeUninit<u8>],
) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt as _;

    const PARALLEL_MIN_BYTES: usize = 8 * 1024 * 1024;
    const MAX_WORKERS: usize = 8;
    const BOUNCE_BYTES: usize = 4 * 1024 * 1024;

    let read_exact_range =
        |mut off: u64, mut rem: &mut [std::mem::MaybeUninit<u8>]| -> std::io::Result<()> {
            // Stage `pread()` through an ordinary pageable bounce buffer so kernel I/O NEVER
            // writes directly into `cuMemHostAlloc` NVIDIA DMA-pinned pages (which stalls at
            // ~16 MB/s on cloud VFIO H100s), then memcpy hot bytes into `rem`.
            let mut bounce = vec![0u8; rem.len().min(BOUNCE_BYTES)];
            while !rem.is_empty() {
                let want = rem.len().min(bounce.len());
                match file.read_at(&mut bounce[..want], off) {
                    Ok(0) => {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::UnexpectedEof,
                            "unexpected EOF reading cached GGUF directly into pinned host RAM",
                        ));
                    }
                    Ok(n) => {
                        // SAFETY: `bounce[..n]` holds `n` initialized bytes and `rem[..n]` holds
                        // `n` disjoint writable bytes inside our `cuMemHostAlloc` slice.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                bounce.as_ptr(),
                                rem.as_mut_ptr().cast::<u8>(),
                                n,
                            );
                        }
                        off = off.saturating_add(n as u64);
                        rem = &mut rem[n..];
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(err) => return Err(err),
                }
            }
            Ok(())
        };

    let workers = if dst.len() >= PARALLEL_MIN_BYTES {
        std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(MAX_WORKERS)
    } else {
        1
    };
    if workers <= 1 {
        return read_exact_range(start_offset, dst);
    }
    let chunk_len = dst.len().div_ceil(workers);
    let first_err: Option<std::io::Error> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        let mut rem = dst;
        let mut cur_off = start_offset;
        while !rem.is_empty() {
            let take = rem.len().min(chunk_len);
            let (piece, tail) = rem.split_at_mut(take);
            let piece_off = cur_off;
            cur_off = cur_off.saturating_add(take as u64);
            rem = tail;
            handles.push(s.spawn(move || read_exact_range(piece_off, piece)));
        }
        let mut err = None;
        for h in handles {
            match h.join() {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    if err.is_none() {
                        err = Some(e);
                    }
                }
                Err(_) => {
                    if err.is_none() {
                        err = Some(std::io::Error::other(
                            "parallel pinned cached-GGUF pread thread panicked",
                        ));
                    }
                }
            }
        }
        err
    });
    if let Some(err) = first_err {
        return Err(err);
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn record_written_span(spans: &mut Vec<(usize, usize)>, start: usize, end: usize) {
    if start >= end {
        return;
    }
    if let Some(last) = spans.last_mut() {
        if last.0 <= start && end <= last.1 {
            return;
        }
        if last.1 == start {
            last.1 = end;
            return;
        }
    }
    spans.push((start, end));
}

enum PinnedHostBacking {
    Empty,
    #[cfg(feature = "cuda")]
    Cuda {
        ptr: *mut u8,
        len: usize,
        device: i32,
        /// `true` iff every byte in `[0..len)` is initialized (`false` for
        /// `try_alloc_uninit_for_device`, avoiding redundant multi-GiB upfront zero-fill).
        initialized: bool,
        /// Coalesced half-open `[start, end)` byte ranges written when `initialized == false`.
        written_spans: Vec<(usize, usize)>,
    },
    #[cfg(test)]
    TestHeap(Box<[u8]>),
}

/// Fallible page-locked (pinned) CUDA host-RAM buffer (`cuMemHostAlloc` with
/// `CU_MEMHOSTALLOC_PORTABLE`, freed on `Drop` via `cuMemFreeHost` with guaranteed current CUDA
/// context) for zero-copy, full-PCIe-bandwidth `ggml_backend_tensor_set` reloads of LLM text
/// encoders after `Map(Level::Ram)`.
///
/// Always checks live host-RAM admission before pinning and returns `None` on non-CUDA builds,
/// driver error, or `CUDA_ERROR_OUT_OF_MEMORY` so callers degrade seamlessly.
pub struct PinnedHostBuf {
    backing: PinnedHostBacking,
}

// SAFETY: Portable CUDA pinned host memory (`CU_MEMHOSTALLOC_PORTABLE`) and empty/test heap
// buffers are safe to send across threads and share immutably across reader threads.
unsafe impl Send for PinnedHostBuf {}
// SAFETY: Shared immutable access (`as_ptr`/`as_slice`/`slice_written`) is thread-safe; mutation
// requires `&mut self`.
unsafe impl Sync for PinnedHostBuf {}

impl PinnedHostBuf {
    /// Fallibly allocate `bytes` of zero-initialized portable CUDA pinned host RAM on device 0.
    pub fn try_alloc(bytes: usize) -> Option<Self> {
        Self::try_alloc_for_device(bytes, 0)
    }

    /// Fallibly allocate `bytes` of UNINITIALIZED portable CUDA pinned host RAM using `device`
    /// without a redundant multi-GiB zero-fill pass before disk reads overwrite the slots.
    ///
    /// Populated slots are written via [`Self::write_from_slice`] (or [`Self::zero_and_slice_mut`])
    /// and read safely via [`Self::slice_written`].
    pub fn try_alloc_uninit_for_device(bytes: usize, device: i32) -> Option<Self> {
        if bytes == 0 {
            return Some(Self {
                backing: PinnedHostBacking::Empty,
            });
        }
        let _host_pin = varena::ledger::host::try_reserve_pin(bytes as u64, 0)?;
        #[cfg(feature = "cuda")]
        {
            let ptr = cuda_host_alloc::try_alloc_pinned(bytes, device)?;
            Some(Self {
                backing: PinnedHostBacking::Cuda {
                    ptr,
                    len: bytes,
                    device,
                    initialized: false,
                    written_spans: Vec::new(),
                },
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (device, _host_pin);
            None
        }
    }

    /// Fallibly allocate `bytes` of zero-initialized portable CUDA pinned host RAM using `device`
    /// if no CUDA context is current on the calling thread.
    pub fn try_alloc_for_device(bytes: usize, device: i32) -> Option<Self> {
        if bytes == 0 {
            return Some(Self {
                backing: PinnedHostBacking::Empty,
            });
        }
        let _host_pin = varena::ledger::host::try_reserve_pin(bytes as u64, 0)?;
        #[cfg(feature = "cuda")]
        {
            let ptr = cuda_host_alloc::try_alloc_pinned(bytes, device)?;
            // SAFETY: `ptr` owns `bytes` writable bytes returned by `cuMemHostAlloc`.
            unsafe {
                std::ptr::write_bytes(ptr, 0, bytes);
            }
            Some(Self {
                backing: PinnedHostBacking::Cuda {
                    ptr,
                    len: bytes,
                    device,
                    initialized: true,
                    written_spans: Vec::new(),
                },
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (device, _host_pin);
            None
        }
    }

    /// Fallibly allocate `bytes` of portable CUDA pinned host RAM and populate 100% of it directly
    /// from `file` at `[start_offset .. start_offset + bytes)` WITHOUT an intermediate multi-GiB
    /// zero-initialization pass before overwriting every byte.
    ///
    /// Returns `Ok(None)` when live host admission declines, CUDA is unavailable, or
    /// `cuMemHostAlloc` fails; on I/O error or unwind, frees the pinned allocation cleanly without
    /// ever exposing uninitialized memory.
    pub fn try_alloc_from_file_range_for_device(
        file: &std::fs::File,
        start_offset: u64,
        bytes: usize,
        device: i32,
    ) -> std::io::Result<Option<Self>> {
        if bytes == 0 {
            return Ok(Some(Self {
                backing: PinnedHostBacking::Empty,
            }));
        }
        #[cfg(all(feature = "cuda", unix))]
        {
            let Some(_host_pin) = varena::ledger::host::try_reserve_pin(bytes as u64, 0) else {
                return Ok(None);
            };
            struct UninitPinnedGuard {
                ptr: *mut u8,
                device: i32,
            }
            impl Drop for UninitPinnedGuard {
                fn drop(&mut self) {
                    if !self.ptr.is_null() {
                        // SAFETY: `self.ptr` was allocated by `cuMemHostAlloc` and is freed here
                        // on error or unwind before constructing a `PinnedHostBuf`.
                        unsafe {
                            cuda_host_alloc::free_pinned(self.ptr, self.device);
                        }
                        self.ptr = std::ptr::null_mut();
                    }
                }
            }

            let Some(ptr) = cuda_host_alloc::try_alloc_pinned(bytes, device) else {
                return Ok(None);
            };
            let mut guard = UninitPinnedGuard { ptr, device };
            // Release the in-flight host-pin reservation once `cuMemHostAlloc` has committed the
            // pages to the OS kernel (so concurrent pinners don't double-count during disk pread).
            drop(_host_pin);
            // SAFETY: `ptr` owns `bytes` writable bytes allocated by `cuMemHostAlloc`; wrapping
            // as `&mut [MaybeUninit<u8>]` never assumes prior initialization.
            let uninit_slice = unsafe {
                std::slice::from_raw_parts_mut(ptr.cast::<std::mem::MaybeUninit<u8>>(), bytes)
            };
            parallel_pread_exact_uninit(file, start_offset, uninit_slice)?;
            let ready_ptr = guard.ptr;
            guard.ptr = std::ptr::null_mut();
            Ok(Some(Self {
                backing: PinnedHostBacking::Cuda {
                    ptr: ready_ptr,
                    len: bytes,
                    device,
                    initialized: true,
                    written_spans: Vec::new(),
                },
            }))
        }
        #[cfg(all(feature = "cuda", not(unix)))]
        {
            use std::io::{Read, Seek, SeekFrom};
            let Some(mut buf) = Self::try_alloc_uninit_for_device(bytes, device) else {
                return Ok(None);
            };
            let mut f = file.try_clone()?;
            f.seek(SeekFrom::Start(start_offset))?;
            let mut bounce = vec![0u8; bytes.min(4 * 1024 * 1024)];
            let mut written = 0usize;
            while written < bytes {
                let take = (bytes - written).min(bounce.len());
                f.read_exact(&mut bounce[..take])?;
                let _ = buf.write_from_slice(written, &bounce[..take]);
                written += take;
            }
            if let PinnedHostBacking::Cuda {
                initialized,
                written_spans,
                ..
            } = &mut buf.backing
            {
                *initialized = true;
                written_spans.clear();
            }
            Ok(Some(buf))
        }
        #[cfg(not(feature = "cuda"))]
        {
            if !live_host_admission_allows_pin(bytes) {
                return Ok(None);
            }
            let _ = (file, start_offset, device);
            Ok(None)
        }
    }

    /// Test-only heap-backed constructor exercising exact admission & cache semantics without CUDA.
    #[cfg(test)]
    pub fn try_alloc_for_test(bytes: usize, admission_bytes: i64) -> Option<Self> {
        if !host_admission_allows_pin(admission_bytes, bytes) {
            return None;
        }
        if bytes == 0 {
            return Some(Self {
                backing: PinnedHostBacking::Empty,
            });
        }
        Some(Self {
            backing: PinnedHostBacking::TestHeap(vec![0u8; bytes].into_boxed_slice()),
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        match &self.backing {
            PinnedHostBacking::Empty => 0,
            #[cfg(feature = "cuda")]
            PinnedHostBacking::Cuda { len, .. } => *len,
            #[cfg(test)]
            PinnedHostBacking::TestHeap(b) => b.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        match &self.backing {
            PinnedHostBacking::Empty => std::ptr::NonNull::dangling().as_ptr(),
            #[cfg(feature = "cuda")]
            PinnedHostBacking::Cuda { ptr, .. } => *ptr,
            #[cfg(test)]
            PinnedHostBacking::TestHeap(b) => b.as_ptr(),
        }
    }

    /// Copy `src` into `[offset .. offset + src.len())` without requiring prior zeroing of the
    /// whole allocation, returning the initialized slice at `[offset .. offset + src.len())`.
    pub fn write_from_slice(&mut self, offset: usize, src: &[u8]) -> Option<&[u8]> {
        let end = offset.checked_add(src.len())?;
        match &mut self.backing {
            PinnedHostBacking::Empty => (end == 0).then_some(&[][..]),
            #[cfg(feature = "cuda")]
            PinnedHostBacking::Cuda {
                ptr,
                len,
                initialized,
                written_spans,
                ..
            } => {
                if end > *len {
                    return None;
                }
                if src.is_empty() {
                    return Some(&[]);
                }
                // SAFETY: `end <= *len` guarantees `[ptr + offset .. ptr + end)` lies inside this
                // uniquely owned `cuMemHostAlloc` allocation and cannot alias `src`.
                unsafe {
                    std::ptr::copy_nonoverlapping(src.as_ptr(), ptr.add(offset), src.len());
                }
                if !*initialized {
                    record_written_span(written_spans, offset, end);
                }
                // SAFETY: We just initialized `[ptr + offset .. ptr + end)`.
                Some(unsafe { std::slice::from_raw_parts(ptr.add(offset), src.len()) })
            }
            #[cfg(test)]
            PinnedHostBacking::TestHeap(b) => {
                let dst = b.get_mut(offset..end)?;
                dst.copy_from_slice(src);
                Some(&*dst)
            }
        }
    }

    /// Return a mutable initialized slice for `[offset .. offset + len)`, zeroing ONLY that
    /// range on demand if the buffer was allocated uninitialized (never zeroing unrelated GiB).
    pub fn zero_and_slice_mut(&mut self, offset: usize, len: usize) -> Option<&mut [u8]> {
        let end = offset.checked_add(len)?;
        match &mut self.backing {
            PinnedHostBacking::Empty => (end == 0).then_some(&mut [][..]),
            #[cfg(feature = "cuda")]
            PinnedHostBacking::Cuda {
                ptr,
                len: total,
                initialized,
                written_spans,
                ..
            } => {
                if end > *total {
                    return None;
                }
                if len == 0 {
                    return Some(&mut []);
                }
                if !*initialized
                    && !written_spans
                        .iter()
                        .any(|&(s, e)| s <= offset && end <= e)
                {
                    // SAFETY: `end <= *total` and `self` uniquely owns `[ptr + offset .. ptr + end)`.
                    unsafe {
                        std::ptr::write_bytes(ptr.add(offset), 0, len);
                    }
                    record_written_span(written_spans, offset, end);
                }
                // SAFETY: `[ptr + offset .. ptr + end)` is initialized and uniquely borrowed.
                Some(unsafe { std::slice::from_raw_parts_mut(ptr.add(offset), len) })
            }
            #[cfg(test)]
            PinnedHostBacking::TestHeap(b) => b.get_mut(offset..end),
        }
    }

    /// Return an immutable slice for `[offset .. offset + len)` iff that range has been written
    /// (or the entire buffer is initialized). Safe to call from non-`unsafe` modules.
    pub fn slice_written(&self, offset: usize, len: usize) -> Option<&[u8]> {
        let end = offset.checked_add(len)?;
        match &self.backing {
            PinnedHostBacking::Empty => (end == 0).then_some(&[][..]),
            #[cfg(feature = "cuda")]
            PinnedHostBacking::Cuda {
                ptr,
                len: total,
                initialized,
                written_spans,
                ..
            } => {
                if end > *total {
                    return None;
                }
                if len == 0 {
                    return Some(&[]);
                }
                if *initialized
                    || written_spans
                        .iter()
                        .any(|&(s, e)| s <= offset && end <= e)
                {
                    // SAFETY: `[ptr + offset .. ptr + end)` is guaranteed initialized above.
                    Some(unsafe { std::slice::from_raw_parts(ptr.add(offset), len) })
                } else {
                    None
                }
            }
            #[cfg(test)]
            PinnedHostBacking::TestHeap(b) => b.get(offset..end),
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        match &self.backing {
            PinnedHostBacking::Empty => &[],
            #[cfg(feature = "cuda")]
            PinnedHostBacking::Cuda {
                ptr,
                len,
                initialized,
                ..
            } => {
                assert!(
                    *initialized,
                    "as_slice called on partially initialized PinnedHostBuf; use slice_written"
                );
                // SAFETY: `*initialized` guarantees `ptr` owns `len` initialized bytes for `&self`.
                unsafe { std::slice::from_raw_parts(*ptr, *len) }
            }
            #[cfg(test)]
            PinnedHostBacking::TestHeap(b) => b,
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        match &mut self.backing {
            PinnedHostBacking::Empty => &mut [],
            #[cfg(feature = "cuda")]
            PinnedHostBacking::Cuda {
                ptr,
                len,
                initialized,
                written_spans,
                ..
            } => {
                if !*initialized {
                    // SAFETY: `ptr` owns `len` writable bytes uniquely borrowed by `&mut self`.
                    unsafe {
                        std::ptr::write_bytes(*ptr, 0, *len);
                    }
                    *initialized = true;
                    written_spans.clear();
                }
                // SAFETY: `ptr` owns `len` initialized bytes uniquely borrowed by `&mut self`.
                unsafe { std::slice::from_raw_parts_mut(*ptr, *len) }
            }
            #[cfg(test)]
            PinnedHostBacking::TestHeap(b) => b,
        }
    }
}

impl Drop for PinnedHostBuf {
    fn drop(&mut self) {
        #[cfg(feature = "cuda")]
        if let PinnedHostBacking::Cuda { ptr, device, .. } = &mut self.backing
            && !ptr.is_null()
        {
            // SAFETY: `*ptr` was allocated by `cuMemHostAlloc` and is owned exclusively by `self`.
            // `free_pinned` guarantees a current CUDA context even if `Drop` runs off-thread.
            unsafe {
                cuda_host_alloc::free_pinned(*ptr, *device);
            }
            *ptr = std::ptr::null_mut();
        }
    }
}

// --------------------------------------------------------------------------- zero-copy aligned pageable host buffer

/// Alignment (in bytes) guaranteed by [`AlignedHostBuf`]: satisfies `ggml`'s `TENSOR_ALIGNMENT`
/// (32 B) and 64-byte cache-line / SIMD alignment on every platform.
pub const ALIGNED_HOST_BUF_ALIGN: usize = 64;

/// Minimum byte length above which [`AlignedHostBuf`] uses anonymous `mmap` on Linux
/// (`x86_64` / `aarch64`) so multi-GiB CPU-resident PLE tables skip redundant zero-fill page
/// faults on cold allocation and return pages directly to the OS via `munmap` on `Drop`.
///
/// Intentionally does NOT call `madvise(MADV_HUGEPAGE)`: on Linux hosts using the standard
/// `transparent_hugepage/defrag = [madvise]` default, opting a 13+ GiB mapping into THP forces
/// synchronous direct memory compaction across parallel `tensorfs-io` page-faulting threads on
/// fragmented multi-tenant GPU hosts (turning a ~12 s Qwen4 cold load into a >10 min kernel
/// compaction stall).
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
const ALIGNED_HOST_MMAP_MIN_BYTES: usize = 2 * 1024 * 1024;

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod linux_anon_mmap {
    use std::ffi::{c_int, c_void};

    const PROT_READ: c_int = 0x1;
    const PROT_WRITE: c_int = 0x2;
    const MAP_PRIVATE: c_int = 0x02;
    const MAP_ANONYMOUS: c_int = 0x20;

    unsafe extern "C" {
        fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, length: usize) -> c_int;
    }

    pub(super) fn try_alloc_zeroed(len: usize) -> Option<std::ptr::NonNull<u8>> {
        // SAFETY: Anonymous private mapping (`fd = -1`, `offset = 0`) has no preconditions and
        // returns OS-guaranteed zero-initialized, page-aligned memory (or `MAP_FAILED`).
        let raw = unsafe {
            mmap(
                std::ptr::null_mut(),
                len,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        let map_failed = usize::MAX as *mut c_void;
        if raw.is_null() || raw == map_failed {
            return None;
        }
        std::ptr::NonNull::new(raw.cast::<u8>())
    }

    pub(super) unsafe fn free(ptr: std::ptr::NonNull<u8>, len: usize) {
        // SAFETY: Caller guarantees `(ptr, len)` came from `try_alloc_zeroed` and is unmapped once.
        let _ = unsafe { munmap(ptr.as_ptr().cast::<c_void>(), len) };
    }
}

enum AlignedHostBacking {
    Empty,
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    Mmap {
        ptr: std::ptr::NonNull<u8>,
        len: usize,
    },
    Heap {
        ptr: std::ptr::NonNull<u8>,
        len: usize,
    },
}

/// Fallible, 64-byte-aligned OS-pageable host-RAM buffer for zero-copy CPU tensor borrowing
/// across `Map(Level::Ram)` reloads (e.g. Qwen4's ~13.4 GiB `per_layer_token_embd.weight`).
///
/// Unlike [`PinnedHostBuf`], this buffer is ordinary pageable RAM (never `cuMemHostAlloc`
/// page-locked). Wrapping it in `Arc<AlignedHostBuf>` allows [`crate::loader::PinnedModelWeights`]
/// and `llama.cpp`'s CPU `ggml_backend_buffer_t` to share the exact same physical pages with zero
/// reallocation, zero page faults, and zero RAM-to-RAM `memcpy` on warm reloads while freeing the
/// memory immediately once the last `Arc` owner drops.
pub struct AlignedHostBuf {
    backing: AlignedHostBacking,
}

// SAFETY: `AlignedHostBuf` exclusively owns its heap/mmap allocation; immutable reads are
// thread-safe and mutation requires `&mut self`.
unsafe impl Send for AlignedHostBuf {}
// SAFETY: Shared immutable access (`as_ptr`/`as_slice`) is thread-safe.
unsafe impl Sync for AlignedHostBuf {}

impl AlignedHostBuf {
    /// Fallibly allocate `len` zero-initialized bytes aligned to [`ALIGNED_HOST_BUF_ALIGN`],
    /// returning `None` on overflow or allocation failure without aborting.
    pub fn try_alloc_zeroed(len: usize) -> Option<Self> {
        if len == 0 {
            return Some(Self {
                backing: AlignedHostBacking::Empty,
            });
        }
        let layout = std::alloc::Layout::from_size_align(len, ALIGNED_HOST_BUF_ALIGN).ok()?;
        #[cfg(all(
            target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        if len >= ALIGNED_HOST_MMAP_MIN_BYTES {
            let ptr = linux_anon_mmap::try_alloc_zeroed(len)?;
            return Some(Self {
                backing: AlignedHostBacking::Mmap { ptr, len },
            });
        }
        // SAFETY: `layout.size() == len > 0` and alignment is a power of two (`64`).
        let raw = unsafe { std::alloc::alloc_zeroed(layout) };
        let ptr = std::ptr::NonNull::new(raw)?;
        Some(Self {
            backing: AlignedHostBacking::Heap { ptr, len },
        })
    }

    /// Fallibly copy `src` into a newly allocated [`AlignedHostBuf`].
    pub fn from_slice(src: &[u8]) -> Option<Self> {
        let mut buf = Self::try_alloc_zeroed(src.len())?;
        buf.as_mut_slice().copy_from_slice(src);
        Some(buf)
    }

    #[inline]
    pub fn len(&self) -> usize {
        match &self.backing {
            AlignedHostBacking::Empty => 0,
            #[cfg(all(
                target_os = "linux",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            AlignedHostBacking::Mmap { len, .. } => *len,
            AlignedHostBacking::Heap { len, .. } => *len,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Base pointer guaranteed to be aligned to [`ALIGNED_HOST_BUF_ALIGN`] (64 bytes).
    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        match &self.backing {
            AlignedHostBacking::Empty => ALIGNED_HOST_BUF_ALIGN as *const u8,
            #[cfg(all(
                target_os = "linux",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            AlignedHostBacking::Mmap { ptr, .. } => ptr.as_ptr(),
            AlignedHostBacking::Heap { ptr, .. } => ptr.as_ptr(),
        }
    }

    /// Raw writable base pointer guaranteed to be aligned to [`ALIGNED_HOST_BUF_ALIGN`] (64 bytes),
    /// retaining original read/write allocation provenance for controlled one-time cold-load
    /// initialization of a freshly allocated `Arc<AlignedHostBuf>` before any reader observes it.
    #[inline]
    pub fn as_mut_ptr_raw(&self) -> *mut u8 {
        match &self.backing {
            AlignedHostBacking::Empty => ALIGNED_HOST_BUF_ALIGN as *mut u8,
            #[cfg(all(
                target_os = "linux",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            AlignedHostBacking::Mmap { ptr, .. } => ptr.as_ptr(),
            AlignedHostBacking::Heap { ptr, .. } => ptr.as_ptr(),
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        match &self.backing {
            AlignedHostBacking::Empty => &[],
            #[cfg(all(
                target_os = "linux",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            AlignedHostBacking::Mmap { ptr, len } => {
                // SAFETY: `ptr` owns `len` OS-zeroed bytes for the lifetime of `&self`.
                unsafe { std::slice::from_raw_parts(ptr.as_ptr(), *len) }
            }
            AlignedHostBacking::Heap { ptr, len } => {
                // SAFETY: `ptr` owns `len` initialized bytes for the lifetime of `&self`.
                unsafe { std::slice::from_raw_parts(ptr.as_ptr(), *len) }
            }
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        match &mut self.backing {
            AlignedHostBacking::Empty => &mut [],
            #[cfg(all(
                target_os = "linux",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            AlignedHostBacking::Mmap { ptr, len } => {
                // SAFETY: `ptr` owns `len` OS-zeroed bytes uniquely borrowed by `&mut self`.
                unsafe { std::slice::from_raw_parts_mut(ptr.as_ptr(), *len) }
            }
            AlignedHostBacking::Heap { ptr, len } => {
                // SAFETY: `ptr` owns `len` initialized bytes uniquely borrowed by `&mut self`.
                unsafe { std::slice::from_raw_parts_mut(ptr.as_ptr(), *len) }
            }
        }
    }
}

impl Drop for AlignedHostBuf {
    fn drop(&mut self) {
        match &self.backing {
            AlignedHostBacking::Empty => {}
            #[cfg(all(
                target_os = "linux",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            AlignedHostBacking::Mmap { ptr, len } => {
                // SAFETY: `(*ptr, *len)` was returned by `linux_anon_mmap::try_alloc_zeroed`.
                unsafe { linux_anon_mmap::free(*ptr, *len) };
            }
            AlignedHostBacking::Heap { ptr, len } => {
                if let Ok(layout) =
                    std::alloc::Layout::from_size_align(*len, ALIGNED_HOST_BUF_ALIGN)
                {
                    // SAFETY: `ptr` was allocated with `alloc_zeroed(layout)` and is freed once.
                    unsafe { std::alloc::dealloc(ptr.as_ptr(), layout) };
                }
            }
        }
    }
}

/// Ownership token passed as `release_ctx` to `cozy_ggml_borrowed_cpu_buffer_from_ptr`.
///
/// Retains a strong `Arc<AlignedHostBuf>` for the entire lifetime of `llama.cpp`'s borrowed CPU
/// `ggml_backend_buffer_t`, preventing use-after-free even if [`crate::server::PinnedGgufHostCache`]
/// evicts or clears its cache entry while a live `LlamaEngine` is still running.
pub struct BorrowedHostBufferLease {
    _buf: Arc<AlignedHostBuf>,
}

impl BorrowedHostBufferLease {
    /// Box an `Arc<AlignedHostBuf>` lease for `cozy_ggml_borrowed_cpu_buffer_from_ptr`.
    pub fn into_raw(buf: Arc<AlignedHostBuf>) -> *mut c_void {
        Box::into_raw(Box::new(Self { _buf: buf })).cast::<c_void>()
    }

    /// Reclaim a raw lease pointer when `cozy_ggml_borrowed_cpu_buffer_from_ptr` fails before
    /// taking ownership.
    ///
    /// # Safety
    /// `release_ctx` must be null or a pointer returned by [`Self::into_raw`] that has not been
    /// released or reclaimed before.
    pub unsafe fn reclaim_raw(release_ctx: *mut c_void) {
        if !release_ctx.is_null() {
            // SAFETY: Caller transfers exclusive ownership of the boxed lease back to Rust.
            drop(unsafe { Box::from_raw(release_ctx.cast::<Self>()) });
        }
    }
}

/// `extern "C"` release callback for `cozy_ggml_borrowed_cpu_buffer_from_ptr`.
///
/// Never unwinds across the C ABI boundary.
///
/// # Safety
/// `release_ctx` must be null or a pointer returned by [`BorrowedHostBufferLease::into_raw`],
/// passed at most once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cozy_release_borrowed_host_buffer(release_ctx: *mut c_void) {
    if release_ctx.is_null() {
        return;
    }
    let _ = std::panic::catch_unwind(|| {
        // SAFETY: `release_ctx` was created by `BorrowedHostBufferLease::into_raw` and freed once.
        drop(unsafe { Box::from_raw(release_ctx.cast::<BorrowedHostBufferLease>()) });
    });
}

// --------------------------------------------------------------------------- pipelined async H2D uploader

/// Lightweight non-blocking CUDA stream uploader for pipelining page-locked host-to-device tensor
/// copies across a `llama_model_init_from_user` pass with a single `cuStreamSynchronize` at the
/// end instead of per-tensor pipeline stalls.
///
/// Guarantees in [`Drop`] that any queued async DMA copies are synchronized before the stream is
/// destroyed (preventing dangling DMA reads if an early error or unwind occurs).
pub struct AsyncH2dUploader {
    #[cfg(feature = "cuda")]
    device: i32,
    #[cfg(feature = "cuda")]
    stream: usize,
    queued_copies: u64,
    queued_bytes: u64,
    synced: bool,
}

// SAFETY: `AsyncH2dUploader` owns exclusive mutable access to its CUDA stream handle.
unsafe impl Send for AsyncH2dUploader {}

impl AsyncH2dUploader {
    /// Attempt to open a dedicated non-blocking upload stream on `device`.
    ///
    /// Returns `None` on non-CUDA builds or when the CUDA driver API is unavailable, allowing
    /// callers to fall back seamlessly to `ggml_backend_tensor_set`.
    pub fn try_new(device: i32) -> Option<Self> {
        #[cfg(feature = "cuda")]
        {
            let stream = cuda_host_alloc::try_create_stream(device)?;
            Some(Self {
                device,
                stream,
                queued_copies: 0,
                queued_bytes: 0,
                synced: true,
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = device;
            None
        }
    }

    /// Queue an asynchronous host-to-device DMA transfer from `src_host_ptr` (page-locked host
    /// memory) into `dst_dev_ptr` (`CUdeviceptr` on `self.device`).
    ///
    /// # Safety
    /// `dst_dev_ptr` must be valid device memory of at least `bytes` bytes on `self.device`, and
    /// `src_host_ptr` must remain valid and unmodified until [`Self::synchronize`] completes.
    pub unsafe fn enqueue_htod(
        &mut self,
        dst_dev_ptr: u64,
        src_host_ptr: *const c_void,
        bytes: usize,
    ) -> Result<(), c_int> {
        if bytes == 0 {
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        {
            // SAFETY: Caller upholds device/host buffer validity until `synchronize()`.
            unsafe {
                cuda_host_alloc::memcpy_htod_async(
                    self.device,
                    self.stream,
                    dst_dev_ptr,
                    src_host_ptr,
                    bytes,
                )?;
            }
            self.queued_copies = self.queued_copies.saturating_add(1);
            self.queued_bytes = self.queued_bytes.saturating_add(bytes as u64);
            self.synced = false;
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (dst_dev_ptr, src_host_ptr);
            Err(-1)
        }
    }

    /// Block until every previously queued H2D DMA copy on this uploader's stream has completed.
    pub fn synchronize(&mut self) -> Result<(), c_int> {
        if self.synced || self.queued_copies == 0 {
            self.synced = true;
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        {
            let res = cuda_host_alloc::stream_synchronize(self.device, self.stream);
            self.synced = true;
            res
        }
        #[cfg(not(feature = "cuda"))]
        {
            self.synced = true;
            Ok(())
        }
    }

    #[inline]
    pub fn queued_copies(&self) -> u64 {
        self.queued_copies
    }

    #[inline]
    pub fn queued_bytes(&self) -> u64 {
        self.queued_bytes
    }
}

impl Drop for AsyncH2dUploader {
    fn drop(&mut self) {
        #[cfg(feature = "cuda")]
        if self.stream != 0 {
            if !self.synced && self.queued_copies > 0 {
                let _ = cuda_host_alloc::stream_synchronize(self.device, self.stream);
                self.synced = true;
            }
            // SAFETY: Stream was synchronized above and is destroyed once here.
            unsafe {
                cuda_host_alloc::stream_destroy(self.device, self.stream);
            }
            self.stream = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c_abi_alloc_and_free_enforce_budget_and_track_peaks() {
        let backend = Arc::new(AccountingBackend::new());
        let bridge = AllocatorBridge::new(backend, Some(1024));
        let ggml_alloc = bridge.as_ggml_allocator();
        let alloc_fn = ggml_alloc.alloc.expect("alloc callback set");
        let free_fn = ggml_alloc.free.expect("free callback set");

        // SAFETY: `ggml_alloc.ctx` points to `bridge`, which lives for the duration of the test.
        let p1 = unsafe { alloc_fn(ggml_alloc.ctx, 0, 512) };
        assert!(!p1.is_null());
        // SAFETY: `ggml_alloc.ctx` points to `bridge`, which lives for the duration of the test.
        let p2 = unsafe { alloc_fn(ggml_alloc.ctx, 0, 512) };
        assert!(!p2.is_null());
        assert_ne!(p1, p2);

        // Next allocation exceeds the 1024 B budget and returns NULL cleanly without panicking.
        // SAFETY: `ggml_alloc.ctx` points to `bridge`, which lives for the duration of the test.
        let p3 = unsafe { alloc_fn(ggml_alloc.ctx, 0, 64) };
        assert!(p3.is_null());

        let snap = bridge.snapshot();
        assert_eq!(snap.live_bytes, 1024);
        assert_eq!(snap.peak_bytes, 1024);
        assert_eq!(snap.active_allocations, 2);
        assert_eq!(snap.total_allocations, 2);
        assert_eq!(snap.refused_allocations, 1);

        // Freeing p1 restores room for a 256 B allocation while preserving peak_bytes.
        // SAFETY: `p1` was allocated through `bridge`.
        unsafe { free_fn(ggml_alloc.ctx, 0, p1, 512) };
        // SAFETY: `ggml_alloc.ctx` points to `bridge`, which lives for the duration of the test.
        let p4 = unsafe { alloc_fn(ggml_alloc.ctx, 0, 256) };
        assert!(!p4.is_null());

        let snap = bridge.snapshot();
        assert_eq!(snap.live_bytes, 768);
        assert_eq!(snap.peak_bytes, 1024);
        assert_eq!(snap.active_allocations, 2);
        assert_eq!(snap.total_frees, 1);

        // Double-free of p1 is caught safely and increments mismatched_frees.
        // SAFETY: Testing double-free guard with a valid `bridge` context pointer.
        unsafe { free_fn(ggml_alloc.ctx, 0, p1, 512) };
        assert_eq!(bridge.snapshot().mismatched_frees, 1);
        assert_eq!(bridge.snapshot().live_bytes, 768);

        // Release remaining allocations.
        // SAFETY: `p2` and `p4` are live pointers allocated through `bridge`.
        unsafe {
            free_fn(ggml_alloc.ctx, 0, p2, 512);
            free_fn(ggml_alloc.ctx, 0, p4, 256);
        }
        let final_snap = bridge.snapshot();
        assert_eq!(final_snap.live_bytes, 0);
        assert_eq!(final_snap.active_allocations, 0);
        assert_eq!(final_snap.total_allocations, 3);
        assert_eq!(final_snap.total_bytes_allocated, 1280);
        assert_eq!(final_snap.total_frees, 3);
    }

    #[test]
    fn null_context_and_zero_size_are_safely_refused() {
        let backend = Arc::new(AccountingBackend::new());
        let bridge = AllocatorBridge::new(backend, Some(4096));
        let ggml_alloc = bridge.as_ggml_allocator();

        // SAFETY: Null context must return NULL without dereferencing.
        let p_null = unsafe { cozy_varena_cuda_alloc(std::ptr::null_mut(), 0, 128) };
        assert!(p_null.is_null());

        // SAFETY: Valid context with zero size must return NULL and record a refusal.
        let p_zero = unsafe { cozy_varena_cuda_alloc(ggml_alloc.ctx, 0, 0) };
        assert!(p_zero.is_null());
        assert_eq!(bridge.snapshot().refused_allocations, 1);

        assert_eq!(bridge.alloc(0, 0), Err(AllocError::ZeroSize { device: 0 }));
        assert_eq!(bridge.snapshot().refused_allocations, 2);
    }

    #[test]
    fn uninstall_refused_while_allocations_live_and_allowed_once_freed() {
        let backend = Arc::new(AccountingBackend::new());
        let bridge = AllocatorBridge::new(backend, Some(4096));
        let ptr = bridge.alloc(0, 512).expect("alloc on device 0");

        let mut unregistered = false;
        let err = bridge
            .uninstall_with(0, |_| unregistered = true)
            .expect_err("must refuse uninstall while device 0 has live allocation");
        assert_eq!(err, AllocError::ActiveAllocations { device: 0, active: 1 });
        assert!(!unregistered, "unregister callback must not run on refusal");

        // An idle peer GPU (device 1) can still be uninstalled independently.
        let mut dev1_unregistered = false;
        bridge
            .uninstall_with(1, |_| dev1_unregistered = true)
            .expect("device 1 has zero live allocations");
        assert!(dev1_unregistered);

        // Once device 0's allocation is freed, uninstall succeeds.
        assert!(bridge.free(0, ptr, 512));
        bridge
            .uninstall_with(0, |_| unregistered = true)
            .expect("uninstall succeeds when quiescent");
        assert!(unregistered);
    }

    #[test]
    fn multi_gpu_same_address_does_not_collide_and_wrong_device_free_is_rejected() {
        struct SameAddrPerDeviceBackend;
        impl DeviceBackend for SameAddrPerDeviceBackend {
            fn alloc_raw(&self, device: i32, _size: usize) -> Result<(usize, u64), AllocError> {
                // Intentionally return the same virtual address across distinct GPU devices.
                Ok((0x2000_0000, (device as u64) + 1))
            }
            fn free_raw(&self, _device: i32, _addr: usize, _token: u64, _size: usize) {}
        }

        let bridge = AllocatorBridge::new(Arc::new(SameAddrPerDeviceBackend), Some(4096));
        let p0 = bridge.alloc(0, 256).expect("alloc dev 0");
        let p1 = bridge.alloc(1, 512).expect("alloc dev 1");
        assert_eq!(p0, p1);
        assert_eq!(bridge.snapshot().active_allocations, 2);
        assert_eq!(bridge.snapshot().live_bytes, 768);
        assert_eq!(bridge.active_allocations_on(0), 1);
        assert_eq!(bridge.active_allocations_on(1), 1);

        // Freeing on device 0 must leave device 1's allocation intact.
        assert!(bridge.free(0, p0, 256));
        assert_eq!(bridge.active_allocations_on(0), 0);
        assert_eq!(bridge.active_allocations_on(1), 1);
        assert_eq!(bridge.snapshot().live_bytes, 512);

        // Freeing device 1's pointer with wrong device id (0) must fail as mismatched.
        assert!(!bridge.free(0, p1, 512));
        assert_eq!(bridge.snapshot().mismatched_frees, 1);
        assert_eq!(bridge.active_allocations_on(1), 1);

        // Freeing on the right device (1) releases cleanly.
        assert!(bridge.free(1, p1, 512));
        assert_eq!(bridge.snapshot().active_allocations, 0);
        assert_eq!(bridge.snapshot().live_bytes, 0);
    }

    #[test]
    fn install_retains_arc_strong_count_until_uninstall_or_replacement() {
        let dev = 91;
        let bridge = AllocatorBridge::new(Arc::new(AccountingBackend::new()), Some(4096));
        assert_eq!(Arc::strong_count(&bridge), 1);

        let mut registered: Option<GgmlBackendCudaAllocator> = None;
        bridge.install_registered_with(dev, |d, alloc| {
            assert_eq!(d, dev);
            assert_eq!(alloc.ctx, Arc::as_ptr(&bridge) as *mut c_void);
            registered = Some(*alloc);
        });
        assert_eq!(
            Arc::strong_count(&bridge),
            2,
            "registry must retain a strong Arc while installed"
        );

        // Re-installing the same bridge on the same device must not leak additional clones.
        bridge.install_registered_with(dev, |d, _| assert_eq!(d, dev));
        assert_eq!(Arc::strong_count(&bridge), 2);

        // Dropping the caller's Arc without uninstalling must still keep the bridge alive so C
        // callbacks cannot observe a dangling ctx pointer.
        let weak = Arc::downgrade(&bridge);
        drop(bridge);
        assert_eq!(
            weak.strong_count(),
            1,
            "registry must keep bridge alive after caller drops its Arc"
        );

        let ggml_alloc = registered.expect("registered allocator captured");
        let alloc_fn = ggml_alloc.alloc.expect("alloc callback set");
        let free_fn = ggml_alloc.free.expect("free callback set");
        // SAFETY: `ggml_alloc.ctx` remains live because the global registry retains an Arc.
        let ptr = unsafe { alloc_fn(ggml_alloc.ctx, dev, 256) };
        assert!(!ptr.is_null());

        let upgraded = weak.upgrade().expect("bridge still alive in registry");
        assert_eq!(Arc::strong_count(&upgraded), 2);

        // Uninstall must fail while an allocation is live and must keep the Arc retained.
        let mut unregistered = false;
        let err = upgraded
            .uninstall_registered_with(dev, |_| unregistered = true)
            .expect_err("uninstall must refuse while allocations are live");
        assert_eq!(
            err,
            AllocError::ActiveAllocations {
                device: dev,
                active: 1
            }
        );
        assert!(!unregistered);
        assert_eq!(Arc::strong_count(&upgraded), 2);

        // Freeing the allocation allows uninstall, which drops the registry's retained Arc.
        // SAFETY: `ptr` was allocated on `dev` through `ggml_alloc`.
        unsafe { free_fn(ggml_alloc.ctx, dev, ptr, 256) };
        upgraded
            .uninstall_registered_with(dev, |d| {
                assert_eq!(d, dev);
                unregistered = true;
            })
            .expect("uninstall succeeds when quiescent");
        assert!(unregistered);
        assert_eq!(
            Arc::strong_count(&upgraded),
            1,
            "uninstall must drop the registry's retained Arc"
        );

        // Replacing an installed bridge keeps the previous bridge alive during the swap and drops
        // it once the swap completes; stale uninstall of the replaced bridge must be a no-op.
        let dev_swap = 92;
        let first = AllocatorBridge::new(Arc::new(AccountingBackend::new()), Some(1024));
        let second = AllocatorBridge::new(Arc::new(AccountingBackend::new()), Some(1024));
        first.install_registered_with(dev_swap, |_, _| {});
        assert_eq!(Arc::strong_count(&first), 2);

        second.install_registered_with(dev_swap, |_, _| {
            assert_eq!(
                Arc::strong_count(&first),
                2,
                "previous bridge must stay alive until C swap finishes"
            );
        });
        assert_eq!(Arc::strong_count(&first), 1);
        assert_eq!(Arc::strong_count(&second), 2);

        let mut stale_unregistered = false;
        first
            .uninstall_registered_with(dev_swap, |_| stale_unregistered = true)
            .expect("stale bridge uninstall is a no-op");
        assert!(!stale_unregistered);
        assert_eq!(Arc::strong_count(&second), 2);

        let mut second_unregistered = false;
        second
            .uninstall_registered_with(dev_swap, |_| second_unregistered = true)
            .expect("current bridge uninstall succeeds");
        assert!(second_unregistered);
        assert_eq!(Arc::strong_count(&second), 1);
    }

    #[test]
    fn llm_pinned_host_budget_sizing_and_safety_floor() {
        let gib = 1024u64 * 1024 * 1024;
        // Dynamic 70% of actual host RAM with zero arbitrary GiB ceiling across all host sizes.
        for total_gib in [32u64, 64, 128, 180, 256, 512] {
            assert_eq!(
                compute_default_llm_pinned_host_budget_bytes(Some(total_gib * gib)),
                ((u128::from(total_gib) * u128::from(gib) * u128::from(LLM_PINNED_HOST_BUDGET_NUM))
                    / u128::from(LLM_PINNED_HOST_BUDGET_DEN)) as usize
            );
        }
        // A 64 GiB host gets ~44.8 GiB (>= 33 GiB Qwen3-VL-32B TE) when sharing live admission.
        assert!(
            compute_default_llm_pinned_host_budget_bytes(Some(64 * gib)) >= (33 * gib) as usize
        );
        // A 180 GiB H100 pod gets 126 GiB (>= 29 GiB PE + 33 GiB TE = 62 GiB) with no fixed cap!
        assert!(
            compute_default_llm_pinned_host_budget_bytes(Some(180 * gib)) >= (62 * gib) as usize
        );
        // Unknown host RAM falls back conservatively.
        assert_eq!(
            compute_default_llm_pinned_host_budget_bytes(None),
            FALLBACK_LLM_PINNED_HOST_BUDGET_BYTES
        );
        // Admission check directly honors `host_ram_budget_and_admission()` with zero double-floor.
        let exact = (1024 * 1024) as i64;
        assert!(host_admission_allows_pin(exact, 1024 * 1024));
        assert!(!host_admission_allows_pin(exact - 1, 1024 * 1024));
        assert!(!host_admission_allows_pin(0, 1024 * 1024));
        assert!(!host_admission_allows_pin(-4096, 1024 * 1024));
        assert!(PinnedHostBuf::try_alloc_for_test(4096, exact - 1).is_some());
        assert!(PinnedHostBuf::try_alloc_for_test(1024 * 1024, 512 * 1024).is_none());
    }

    #[test]
    fn host_admission_allows_pageable_ple_respects_headroom_and_unreadable_guard() {
        let gib = 1024u64 * 1024 * 1024;
        let pinned_22g = (22 * gib) as usize;
        let ple_14g = 14 * gib;
        // Required = 22 GiB + 2 * 14 GiB + 2 GiB = 52 GiB.
        assert!(host_admission_allows_pageable_ple(
            (300 * gib) as i64,
            pinned_22g,
            ple_14g
        ));
        assert!(host_admission_allows_pageable_ple(
            (52 * gib) as i64,
            pinned_22g,
            ple_14g
        ));
        assert!(!host_admission_allows_pageable_ple(
            (52 * gib - 1) as i64,
            pinned_22g,
            ple_14g
        ));
        // 64 GiB workstation (~40 GiB admission) safely declines pageable 14 GiB PLE cache.
        assert!(!host_admission_allows_pageable_ple(
            (40 * gib) as i64,
            pinned_22g,
            ple_14g
        ));
        // Zero PLE bytes, non-positive admission, or unreadable host RAM (`i64::MAX`) decline.
        assert!(!host_admission_allows_pageable_ple(
            (300 * gib) as i64,
            pinned_22g,
            0
        ));
        assert!(!host_admission_allows_pageable_ple(0, pinned_22g, ple_14g));
        assert!(!host_admission_allows_pageable_ple(
            i64::MAX,
            pinned_22g,
            ple_14g
        ));
    }

    #[test]
    fn aligned_host_buf_guarantees_alignment_zero_init_and_fallible_oversize() {
        // 1. Empty buffer has aligned non-null pointer and zero length.
        let empty = AlignedHostBuf::try_alloc_zeroed(0).expect("empty aligned buf");
        assert!(empty.is_empty());
        assert_eq!(empty.len(), 0);
        assert_eq!((empty.as_ptr() as usize) % ALIGNED_HOST_BUF_ALIGN, 0);
        assert!(empty.as_slice().is_empty());

        // 2. Small heap-backed buffers (below mmap threshold) are 64-byte aligned and zeroed.
        let mut small = AlignedHostBuf::try_alloc_zeroed(4).expect("4 B aligned buf");
        assert_eq!(small.len(), 4);
        assert_eq!((small.as_ptr() as usize) % ALIGNED_HOST_BUF_ALIGN, 0);
        assert_eq!(small.as_slice(), &[0, 0, 0, 0]);
        small.as_mut_slice().copy_from_slice(&[1, 2, 3, 4]);
        assert_eq!(small.as_slice(), &[1, 2, 3, 4]);

        // 3. Multi-MiB buffer exercises anonymous mmap + THP path on Linux x86_64/aarch64 and
        //    aligned heap allocation elsewhere; must be zeroed, writable, and 64-byte aligned.
        let big_len = 4 * 1024 * 1024;
        let mut big = AlignedHostBuf::try_alloc_zeroed(big_len).expect("4 MiB aligned buf");
        assert_eq!(big.len(), big_len);
        assert_eq!((big.as_ptr() as usize) % ALIGNED_HOST_BUF_ALIGN, 0);
        assert_eq!(big.as_slice()[0], 0);
        assert_eq!(big.as_slice()[big_len - 1], 0);
        big.as_mut_slice()[0] = 0xAA;
        big.as_mut_slice()[big_len - 1] = 0x55;
        assert_eq!(big.as_slice()[0], 0xAA);
        assert_eq!(big.as_slice()[big_len - 1], 0x55);

        // 4. `from_slice` preserves exact content with guaranteed alignment.
        let copied = AlignedHostBuf::from_slice(&[9, 8, 7, 6, 5]).expect("copied buf");
        assert_eq!((copied.as_ptr() as usize) % ALIGNED_HOST_BUF_ALIGN, 0);
        assert_eq!(copied.as_slice(), &[9, 8, 7, 6, 5]);

        // 5. Layout overflow (`usize::MAX`) returns `None` cleanly without aborting.
        assert!(AlignedHostBuf::try_alloc_zeroed(usize::MAX).is_none());
    }

    #[test]
    fn borrowed_host_buffer_lease_maintains_arc_lifetime_across_cache_eviction() {
        let buf = Arc::new(AlignedHostBuf::from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]).unwrap());
        let expected_ptr = buf.as_ptr();
        assert_eq!(Arc::strong_count(&buf), 1);

        // Borrow into a simulated `ggml_backend_buffer_t` lease.
        let raw_lease = BorrowedHostBufferLease::into_raw(Arc::clone(&buf));
        assert!(!raw_lease.is_null());
        assert_eq!(Arc::strong_count(&buf), 2);

        // Simulate cache eviction while the borrowed buffer is still live: backing memory stays
        // alive via the lease's strong `Arc` reference until the C release callback fires.
        let weak = Arc::downgrade(&buf);
        drop(buf);
        let upgraded = weak
            .upgrade()
            .expect("backing buffer must remain alive while borrowed lease exists");
        assert_eq!(upgraded.as_ptr(), expected_ptr);
        assert_eq!(upgraded.as_slice(), &[0xDE, 0xAD, 0xBE, 0xEF]);
        drop(upgraded);

        // Releasing the lease drops the final `Arc` and frees the backing allocation.
        // SAFETY: `raw_lease` was created by `BorrowedHostBufferLease::into_raw` and freed once.
        unsafe { cozy_release_borrowed_host_buffer(raw_lease) };
        assert!(
            weak.upgrade().is_none(),
            "releasing final borrowed lease must drop backing buffer immediately"
        );

        // Null pointer release is a safe no-op.
        // SAFETY: Null pointer is explicitly accepted by `cozy_release_borrowed_host_buffer`.
        unsafe { cozy_release_borrowed_host_buffer(std::ptr::null_mut()) };

        // Failed buffer creation path reclaims lease cleanly without leaking `Arc`.
        let buf2 = Arc::new(AlignedHostBuf::try_alloc_zeroed(64).unwrap());
        let raw_lease2 = BorrowedHostBufferLease::into_raw(Arc::clone(&buf2));
        assert_eq!(Arc::strong_count(&buf2), 2);
        // SAFETY: `raw_lease2` was not passed to C release callback; reclaimed once here.
        unsafe { BorrowedHostBufferLease::reclaim_raw(raw_lease2) };
        assert_eq!(Arc::strong_count(&buf2), 1);
    }

    #[test]
    fn async_h2d_uploader_degrades_gracefully_without_cuda_device() {
        // Invalid device ordinal (and non-CUDA builds) cleanly return `None` for fallback.
        assert!(AsyncH2dUploader::try_new(-1).is_none());
        #[cfg(not(feature = "cuda"))]
        assert!(AsyncH2dUploader::try_new(0).is_none());
    }
}
