//! `varena` C-ABI allocator bridge for `ggml-cuda`.
//!
//! Exports `extern "C"` callbacks (`cozy_varena_cuda_alloc`, `cozy_varena_cuda_free`, and
//! `cozy_varena_release_external_buffer`) matching `ggml_backend_cuda_allocator` from
//! `patches/0001-ggml-cuda-external-device-memory.patch`.
//!
//! Every allocation `ggml-cuda` makes (weights, KV cache, recurrent state, compute scratch,
//! cuBLAS workspaces) flows through one `AllocatorBridge`, keeping the process inside `varena`'s
//! unified GPU memory budget alongside diffusion models.
//!
//! - With `--features cuda`, `VarenaBackend` delegates directly to `varena_client::Gpu` (`vr_v1_*`).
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
        st.budget_bytes = budget_bytes;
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

/// Ownership token passed as `release_ctx` to `ggml_backend_cuda_buffer_from_ptr`.
///
/// When `ggml-cuda` destroys the external buffer, `cozy_varena_release_external_buffer` drops
/// this token and releases the backing allocation or `varena` region pin.
pub struct ExternalBufferLease {
    bridge: Arc<AllocatorBridge>,
    device: i32,
    ptr: usize,
    size: usize,
}

impl ExternalBufferLease {
    /// Allocate a lease box suitable for `ggml_backend_cuda_buffer_from_ptr`'s `release_ctx`.
    pub fn into_raw(bridge: Arc<AllocatorBridge>, device: i32, ptr: *mut c_void, size: usize) -> *mut c_void {
        Box::into_raw(Box::new(Self {
            bridge,
            device,
            ptr: ptr as usize,
            size,
        })) as *mut c_void
    }
}

/// `extern "C"` release callback for `ggml_backend_cuda_buffer_from_ptr`.
///
/// # Safety
/// `release_ctx` must be null or a pointer returned by [`ExternalBufferLease::into_raw`], passed
/// at most once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cozy_varena_release_external_buffer(release_ctx: *mut c_void) {
    if release_ctx.is_null() {
        return;
    }
    let _ = std::panic::catch_unwind(|| {
        // SAFETY: `release_ctx` was created by `ExternalBufferLease::into_raw` and is freed once.
        let lease = unsafe { Box::from_raw(release_ctx as *mut ExternalBufferLease) };
        let _ = lease
            .bridge
            .free(lease.device, lease.ptr as *mut c_void, lease.size);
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

/// Live `varena` v1 C-ABI backend (`--features cuda`), delegating `ggml-cuda` allocations to
/// `varena_client::Gpu::alloc` on an explicit non-default CUDA stream.
#[cfg(feature = "cuda")]
pub struct VarenaBackend {
    devices: Mutex<HashMap<i32, VarenaDeviceState>>,
    allocations: Mutex<HashMap<u64, varena_client::Allocation>>,
    next_token: Mutex<u64>,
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
    gpu: varena_client::Gpu,
    stream: varena_client::Stream,
    owned_stream: Option<OwnedCudaStream>,
}

#[cfg(feature = "cuda")]
impl VarenaBackend {
    /// Open `device` in `varena` and create a dedicated non-blocking CUDA stream owned by this
    /// backend (zero Python, zero CUDA SDK headers).
    pub fn open_device_auto(device: i32) -> Result<Self, AllocError> {
        let owned = OwnedCudaStream::create(device)?;
        let raw_stream = owned.raw_u64();
        let gpu = match varena_client::Gpu::open(device) {
            Ok(g) => g,
            Err(e) => {
                owned.close();
                return Err(AllocError::Backend {
                    device,
                    message: e.to_string(),
                });
            }
        };
        // SAFETY: `owned` belongs to `device`'s primary context and is dropped only after `gpu`,
        // `stream`, and deferred `varena` retirements drain in `Drop for VarenaBackend`.
        let stream = unsafe { gpu.borrow_stream(raw_stream) };
        let mut devices = HashMap::new();
        devices.insert(
            device,
            VarenaDeviceState {
                gpu,
                stream,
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
        let gpu = varena_client::Gpu::open(device).map_err(|e| AllocError::Backend {
            device,
            message: e.to_string(),
        })?;
        // SAFETY: Caller guarantees `raw_stream` is a live primary-context CUDA stream.
        let stream = unsafe { gpu.borrow_stream(raw_stream) };
        let mut devices = HashMap::new();
        devices.insert(
            device,
            VarenaDeviceState {
                gpu,
                stream,
                owned_stream: None,
            },
        );
        Ok(Self {
            devices: Mutex::new(devices),
            allocations: Mutex::new(HashMap::new()),
            next_token: Mutex::new(1),
        })
    }

    /// Query `varena`'s current room snapshot on `device`.
    pub fn room(&self, device: i32) -> Result<varena_client::Room, AllocError> {
        let devs = self.devices.lock().expect("devices lock poisoned");
        let state = devs.get(&device).ok_or_else(|| AllocError::Backend {
            device,
            message: "device not opened in VarenaBackend".into(),
        })?;
        state.gpu.room().map_err(|e| AllocError::Backend {
            device,
            message: e.to_string(),
        })
    }

    /// Query `varena`'s current process stats on `device`.
    pub fn stats(&self, device: i32) -> Result<varena_client::Stats, AllocError> {
        let devs = self.devices.lock().expect("devices lock poisoned");
        let state = devs.get(&device).ok_or_else(|| AllocError::Backend {
            device,
            message: "device not opened in VarenaBackend".into(),
        })?;
        state.gpu.stats().map_err(|e| AllocError::Backend {
            device,
            message: e.to_string(),
        })
    }

    /// Snapshot both `room` and `stats` on `device` as structured JSON for telemetry.
    pub fn telemetry_json(&self, device: i32) -> Option<serde_json::Value> {
        let room = self.room(device).ok()?;
        let stats = self.stats(device).ok()?;
        Some(serde_json::json!({
            "device": device,
            "room": {
                "capacity": room.capacity,
                "working_live": room.working_live,
                "pinned": room.pinned,
                "weights_resident": room.weights_resident,
                "free": room.free,
            },
            "stats": {
                "weights_resident": stats.weights_resident,
                "working_live": stats.working_live,
                "working_capacity": stats.working_capacity,
                "working_mapped": stats.working_mapped,
                "working_pending": stats.working_pending,
                "working_free": stats.working_free,
                "working_peak": stats.working_peak,
                "allocations": stats.allocations,
                "frees": stats.frees,
                "driver_calls": stats.driver_calls,
                "driver_ooms": stats.driver_ooms,
            }
        }))
    }
}

#[cfg(feature = "cuda")]
impl Drop for VarenaBackend {
    fn drop(&mut self) {
        // 1. Drop all live allocations first.
        if let Ok(mut allocs) = self.allocations.lock() {
            allocs.clear();
        }
        // 2. Drop varena `Gpu` + borrowed `Stream` handles while keeping owned CUDA streams alive.
        let mut owned_streams = Vec::new();
        if let Ok(mut devs) = self.devices.lock() {
            for (_, mut st) in devs.drain() {
                if let Some(owned) = st.owned_stream.take() {
                    owned_streams.push(owned);
                }
                drop(st);
            }
        }
        if owned_streams.is_empty() {
            return;
        }
        // 3. Drain deferred varena native retirements before destroying the owned CUDA stream.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let mut drained = false;
        while std::time::Instant::now() < deadline {
            match varena_client::retirement_stats() {
                Ok(stats) if stats.quarantined == 0 && stats.queued == 0 => {
                    drained = true;
                    break;
                }
                Ok(stats) if stats.quarantined > 0 => break,
                Err(_) => break,
                _ => std::thread::sleep(std::time::Duration::from_millis(1)),
            }
        }
        if drained {
            for owned in owned_streams {
                owned.close();
            }
        }
        // If retirement did not drain cleanly, retain stream handles until process exit rather
        // than destroying a stream still referenced by native retirement.
    }
}

#[cfg(feature = "cuda")]
impl DeviceBackend for VarenaBackend {
    fn alloc_raw(&self, device: i32, size: usize) -> Result<(usize, u64), AllocError> {
        let devs = self.devices.lock().expect("devices lock poisoned");
        let state = devs.get(&device).ok_or_else(|| AllocError::Backend {
            device,
            message: "device not opened in VarenaBackend".into(),
        })?;
        let allocation = state
            .gpu
            .alloc(size as u64, &state.stream)
            .map_err(|e| match e.status {
                varena_client::Status::Exhausted => AllocError::Exhausted {
                    device,
                    requested: size,
                    available: 0,
                },
                _ => AllocError::Backend {
                    device,
                    message: e.to_string(),
                },
            })?;
        let ptr = allocation.ptr().map_err(|e| AllocError::Backend {
            device,
            message: e.to_string(),
        })?;
        let mut tok = self.next_token.lock().expect("token lock poisoned");
        let token = *tok;
        *tok += 1;
        self.allocations
            .lock()
            .expect("allocations lock poisoned")
            .insert(token, allocation);
        Ok((ptr as usize, token))
    }

    fn free_raw(&self, _device: i32, _addr: usize, token: u64, _size: usize) {
        if let Some(mut allocation) = self
            .allocations
            .lock()
            .expect("allocations lock poisoned")
            .remove(&token)
        {
            let _ = allocation.free();
        }
    }

    fn reclaim_idle(&self, device: i32) -> u64 {
        let devs = self.devices.lock().expect("devices lock poisoned");
        if let Some(state) = devs.get(&device) {
            state.gpu.reclaim_idle(true).unwrap_or(0)
        } else {
            0
        }
    }

    fn device_vram_room(&self, device: i32) -> Option<(u64, u64)> {
        let room = self.room(device).ok()?;
        Some((room.free, room.capacity))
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
    fn external_buffer_lease_releases_on_callback() {
        let backend = Arc::new(AccountingBackend::new());
        let bridge = AllocatorBridge::new(backend, Some(4096));
        let ptr = bridge.alloc(0, 1024).expect("alloc succeeds");
        assert_eq!(bridge.snapshot().live_bytes, 1024);

        let lease = ExternalBufferLease::into_raw(bridge.clone(), 0, ptr, 1024);
        // SAFETY: `lease` was created by `ExternalBufferLease::into_raw` and invoked once.
        unsafe { cozy_varena_release_external_buffer(lease) };
        assert_eq!(bridge.snapshot().live_bytes, 0);
        assert_eq!(bridge.snapshot().total_frees, 1);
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
}
