//! Apple Silicon Metal unified-memory buffer pool (`MTLResourceStorageModeShared`).
//!
//! On Apple Silicon UMA, CPU and GPU share coherent physical RAM: `MTLBuffer` objects created with
//! `MTLResourceStorageModeShared` (`0`) require **0 PCIe H2D copies** — host writes to
//! `contents()` are directly visible to Metal compute/MPS encoders after command submission, and
//! GPU outputs are directly readable from `contents()` after command buffer completion.
//!
//! All dynamic Objective-C / Metal runtime FFI (`libloading` against `Metal.framework` and
//! `libobjc.A.dylib`) is strictly localized inside this module (`#![allow(unsafe_code)]`,
//! `#![deny(clippy::undocumented_unsafe_blocks)]`). Pure-Rust budget accounting and
//! content-addressed [`ChunkSha256`] deduplication run and are unit-tested on all platforms
//! (including Linux) via [`MetalBufferPool::new_in_memory`].

#![allow(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

use std::collections::HashMap;
use std::ffi::c_void;
use std::fmt;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock, Weak};

/// SHA-256 digest of a chunk's bytes.
pub type ChunkSha256 = [u8; 32];

/// Metal buffer offset / size alignment (256 bytes satisfies macOS constant & shader buffer rules).
pub const METAL_BUFFER_ALIGN: usize = 256;

/// `MTLResourceStorageModeShared` (coherent CPU + GPU unified memory on Apple Silicon).
#[cfg(target_os = "macos")]
const MTL_RESOURCE_STORAGE_MODE_SHARED: usize = 0;

/// Typed error surface for [`MetalBufferPool`] and [`MetalBufferHandle`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MetalError {
    /// Requested allocation would exceed the pool's working-set budget.
    OutOfMemory {
        requested_bytes: usize,
        available_bytes: usize,
    },
    /// Metal runtime or default GPU device is unavailable on this host.
    Unavailable(String),
    /// Metal driver returned a null `MTLBuffer` for a valid in-budget request.
    AllocationFailed { requested_bytes: usize },
    /// Invalid buffer offset, length, or argument.
    Invalid(&'static str),
}

impl fmt::Display for MetalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfMemory {
                requested_bytes,
                available_bytes,
            } => write!(
                f,
                "Metal working-set budget exhausted allocating {requested_bytes} bytes \
                 (available: {available_bytes} bytes)"
            ),
            Self::Unavailable(reason) => write!(f, "Metal runtime unavailable: {reason}"),
            Self::AllocationFailed { requested_bytes } => {
                write!(f, "MTLDevice failed to allocate {requested_bytes} byte shared buffer")
            }
            Self::Invalid(msg) => write!(f, "invalid Metal buffer operation: {msg}"),
        }
    }
}

impl std::error::Error for MetalError {}

/// Convenience result alias for `varena::metal`.
pub type MetalResult<T> = std::result::Result<T, MetalError>;

/// Snapshot of live unified-memory usage and SHA-256 deduplication telemetry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MetalPoolStats {
    /// Live allocated unified bytes across all handles (shared SHA-256 chunks counted ONCE).
    pub used_bytes: usize,
    /// Hard working-set budget in bytes (defaults to `MTLDevice.recommendedMaxWorkingSetSize`).
    pub budget_bytes: usize,
    /// Number of unique live content-addressed SHA-256 buffers currently tracked.
    pub unique_slabs: usize,
    /// Cumulative number of SHA-256 deduplication hits (0 extra bytes allocated).
    pub dedup_hits: u64,
    /// Cumulative number of fresh backing buffers allocated.
    pub allocations: u64,
    /// Cumulative number of backing buffers released.
    pub releases: u64,
}

#[inline]
pub(crate) fn align_up_metal(bytes: usize) -> Option<usize> {
    let min_bytes = bytes.max(1);
    let rem = min_bytes % METAL_BUFFER_ALIGN;
    if rem == 0 {
        Some(min_bytes)
    } else {
        min_bytes.checked_add(METAL_BUFFER_ALIGN - rem)
    }
}

#[cfg(target_os = "macos")]
mod objc {
    use super::{MTL_RESOURCE_STORAGE_MODE_SHARED, MetalError, MetalResult};
    use libloading::Library;
    use std::ffi::{CStr, c_char, c_void};
    use std::sync::OnceLock;

    const METAL_FRAMEWORK: &str = "/System/Library/Frameworks/Metal.framework/Metal";
    const OBJC_DYLIB: &str = "/usr/lib/libobjc.A.dylib";

    pub(crate) type Id = *mut c_void;
    pub(crate) type Sel = *const c_void;

    struct AutoreleasePool<'a> {
        rt: &'a MetalRuntime,
        token: *mut c_void,
    }

    impl<'a> AutoreleasePool<'a> {
        fn new(rt: &'a MetalRuntime) -> Self {
            // SAFETY: `objc_autoreleasePoolPush` creates a thread-local autorelease scope paired
            // strictly with `objc_autoreleasePoolPop` in `Drop`.
            let token = unsafe { (rt.pool_push)() };
            Self { rt, token }
        }
    }

    impl Drop for AutoreleasePool<'_> {
        fn drop(&mut self) {
            // SAFETY: `self.token` came from `objc_autoreleasePoolPush` on the current thread.
            unsafe { (self.rt.pool_pop)(self.token) };
        }
    }

    pub(crate) struct MetalRuntime {
        _metal: Library,
        _objc: Library,
        create_system_default_device: unsafe extern "C" fn() -> Id,
        pool_push: unsafe extern "C" fn() -> *mut c_void,
        pool_pop: unsafe extern "C" fn(*mut c_void),
        msg_id: unsafe extern "C" fn(Id, Sel) -> Id,
        msg_void: unsafe extern "C" fn(Id, Sel),
        msg_u64: unsafe extern "C" fn(Id, Sel) -> u64,
        msg_ptr: unsafe extern "C" fn(Id, Sel) -> *mut c_void,
        msg_cstr: unsafe extern "C" fn(Id, Sel) -> *const c_char,
        msg_new_buf_len: unsafe extern "C" fn(Id, Sel, usize, usize) -> Id,
        msg_new_buf_bytes: unsafe extern "C" fn(Id, Sel, *const c_void, usize, usize) -> Id,
        sel_name: Sel,
        sel_utf8_string: Sel,
        sel_recommended_max_working_set_size: Sel,
        sel_new_buffer_with_length: Sel,
        sel_new_buffer_with_bytes: Sel,
        sel_contents: Sel,
        sel_release: Sel,
    }

    // SAFETY: `Library` handles and Objective-C selectors/function pointers are immutable
    // process-global symbols valid for the lifetime of the loaded system frameworks.
    unsafe impl Send for MetalRuntime {}
    // SAFETY: Same process-global Objective-C runtime symbols; `objc_msgSend` is thread-safe.
    unsafe impl Sync for MetalRuntime {}

    static RUNTIME: OnceLock<MetalResult<MetalRuntime>> = OnceLock::new();

    impl MetalRuntime {
        pub(crate) fn global() -> MetalResult<&'static Self> {
            RUNTIME
                .get_or_init(Self::load)
                .as_ref()
                .map_err(Clone::clone)
        }

        fn load() -> MetalResult<Self> {
            // SAFETY: Loading Apple's documented system Metal framework and Objective-C runtime
            // at fixed absolute paths, copying symbol pointers with their exact C ABI signatures.
            unsafe {
                let metal = Library::new(METAL_FRAMEWORK).map_err(|e| {
                    MetalError::Unavailable(format!("failed to load {METAL_FRAMEWORK}: {e}"))
                })?;
                let objc = Library::new(OBJC_DYLIB).map_err(|e| {
                    MetalError::Unavailable(format!("failed to load {OBJC_DYLIB}: {e}"))
                })?;

                let create_system_default_device = *metal
                    .get::<unsafe extern "C" fn() -> Id>(b"MTLCreateSystemDefaultDevice\0")
                    .map_err(|e| {
                        MetalError::Unavailable(format!(
                            "missing MTLCreateSystemDefaultDevice: {e}"
                        ))
                    })?;
                let sel_register = *objc
                    .get::<unsafe extern "C" fn(*const c_char) -> Sel>(b"sel_registerName\0")
                    .map_err(|e| {
                        MetalError::Unavailable(format!("missing sel_registerName: {e}"))
                    })?;
                let pool_push = *objc
                    .get::<unsafe extern "C" fn() -> *mut c_void>(b"objc_autoreleasePoolPush\0")
                    .map_err(|e| {
                        MetalError::Unavailable(format!("missing objc_autoreleasePoolPush: {e}"))
                    })?;
                let pool_pop = *objc
                    .get::<unsafe extern "C" fn(*mut c_void)>(b"objc_autoreleasePoolPop\0")
                    .map_err(|e| {
                        MetalError::Unavailable(format!("missing objc_autoreleasePoolPop: {e}"))
                    })?;
                let send = *objc
                    .get::<unsafe extern "C" fn()>(b"objc_msgSend\0")
                    .map_err(|e| MetalError::Unavailable(format!("missing objc_msgSend: {e}")))?;

                let msg_id: unsafe extern "C" fn(Id, Sel) -> Id = std::mem::transmute(send);
                let msg_void: unsafe extern "C" fn(Id, Sel) = std::mem::transmute(send);
                let msg_u64: unsafe extern "C" fn(Id, Sel) -> u64 = std::mem::transmute(send);
                let msg_ptr: unsafe extern "C" fn(Id, Sel) -> *mut c_void =
                    std::mem::transmute(send);
                let msg_cstr: unsafe extern "C" fn(Id, Sel) -> *const c_char =
                    std::mem::transmute(send);
                let msg_new_buf_len: unsafe extern "C" fn(Id, Sel, usize, usize) -> Id =
                    std::mem::transmute(send);
                let msg_new_buf_bytes: unsafe extern "C" fn(
                    Id,
                    Sel,
                    *const c_void,
                    usize,
                    usize,
                ) -> Id = std::mem::transmute(send);

                Ok(Self {
                    _metal: metal,
                    _objc: objc,
                    create_system_default_device,
                    pool_push,
                    pool_pop,
                    msg_id,
                    msg_void,
                    msg_u64,
                    msg_ptr,
                    msg_cstr,
                    msg_new_buf_len,
                    msg_new_buf_bytes,
                    sel_name: sel_register(c"name".as_ptr()),
                    sel_utf8_string: sel_register(c"UTF8String".as_ptr()),
                    sel_recommended_max_working_set_size: sel_register(
                        c"recommendedMaxWorkingSetSize".as_ptr(),
                    ),
                    sel_new_buffer_with_length: sel_register(
                        c"newBufferWithLength:options:".as_ptr(),
                    ),
                    sel_new_buffer_with_bytes: sel_register(
                        c"newBufferWithBytes:length:options:".as_ptr(),
                    ),
                    sel_contents: sel_register(c"contents".as_ptr()),
                    sel_release: sel_register(c"release".as_ptr()),
                })
            }
        }

        pub(crate) fn create_default_device(&self) -> MetalResult<Id> {
            // SAFETY: `MTLCreateSystemDefaultDevice` takes no arguments and returns a retained
            // `id<MTLDevice>` or null if no Metal GPU exists.
            let dev = unsafe { (self.create_system_default_device)() };
            if dev.is_null() {
                return Err(MetalError::Unavailable(
                    "MTLCreateSystemDefaultDevice returned null".into(),
                ));
            }
            Ok(dev)
        }

        pub(crate) fn device_name(&self, device: Id) -> String {
            let _pool = AutoreleasePool::new(self);
            // SAFETY: `device` is a valid `id<MTLDevice>`; `name` returns an autoreleased
            // `NSString*` and `UTF8String` returns a NUL-terminated C string valid for `_pool`.
            unsafe {
                let ns = (self.msg_id)(device, self.sel_name);
                if ns.is_null() {
                    return "Apple GPU".to_owned();
                }
                let ptr = (self.msg_cstr)(ns, self.sel_utf8_string);
                if ptr.is_null() {
                    "Apple GPU".to_owned()
                } else {
                    CStr::from_ptr(ptr).to_string_lossy().into_owned()
                }
            }
        }

        pub(crate) fn recommended_max_working_set_size(&self, device: Id) -> usize {
            // SAFETY: `device` is a valid `id<MTLDevice>`; `recommendedMaxWorkingSetSize` returns
            // `uint64_t`.
            let bytes = unsafe { (self.msg_u64)(device, self.sel_recommended_max_working_set_size) };
            usize::try_from(bytes).unwrap_or(usize::MAX)
        }

        pub(crate) fn new_shared_buffer(&self, device: Id, len: usize) -> MetalResult<(Id, *mut u8)> {
            // SAFETY: `device` is a valid `id<MTLDevice>`; `newBufferWithLength:options:` returns
            // a retained `id<MTLBuffer>` (zero-initialized by Metal) or null on failure.
            let buf = unsafe {
                (self.msg_new_buf_len)(
                    device,
                    self.sel_new_buffer_with_length,
                    len,
                    MTL_RESOURCE_STORAGE_MODE_SHARED,
                )
            };
            if buf.is_null() {
                return Err(MetalError::AllocationFailed {
                    requested_bytes: len,
                });
            }
            // SAFETY: `buf` is a newly created non-null shared-mode `id<MTLBuffer>`; `contents`
            // returns a non-null CPU-accessible unified-memory pointer.
            let ptr = unsafe { (self.msg_ptr)(buf, self.sel_contents) }.cast::<u8>();
            if ptr.is_null() {
                self.release(buf);
                return Err(MetalError::AllocationFailed {
                    requested_bytes: len,
                });
            }
            Ok((buf, ptr))
        }

        pub(crate) fn new_shared_buffer_with_bytes(
            &self,
            device: Id,
            src: &[u8],
            alloc_len: usize,
        ) -> MetalResult<(Id, *mut u8)> {
            if src.len() == alloc_len {
                // SAFETY: `src.as_ptr()` is valid for `alloc_len` readable bytes; Metal copies the
                // initial bytes into the newly allocated shared `id<MTLBuffer>`.
                let buf = unsafe {
                    (self.msg_new_buf_bytes)(
                        device,
                        self.sel_new_buffer_with_bytes,
                        src.as_ptr().cast(),
                        alloc_len,
                        MTL_RESOURCE_STORAGE_MODE_SHARED,
                    )
                };
                if buf.is_null() {
                    return Err(MetalError::AllocationFailed {
                        requested_bytes: alloc_len,
                    });
                }
                // SAFETY: `buf` is a non-null shared `id<MTLBuffer>`.
                let ptr = unsafe { (self.msg_ptr)(buf, self.sel_contents) }.cast::<u8>();
                if ptr.is_null() {
                    self.release(buf);
                    return Err(MetalError::AllocationFailed {
                        requested_bytes: alloc_len,
                    });
                }
                return Ok((buf, ptr));
            }
            let (buf, ptr) = self.new_shared_buffer(device, alloc_len)?;
            if !src.is_empty() {
                // SAFETY: `ptr` points to `alloc_len >= src.len()` writable unified-memory bytes,
                // newly allocated and not yet shared with any other thread or GPU command.
                unsafe {
                    std::ptr::copy_nonoverlapping(src.as_ptr(), ptr, src.len());
                }
            }
            Ok((buf, ptr))
        }

        pub(crate) fn release(&self, obj: Id) {
            if !obj.is_null() {
                // SAFETY: `obj` is a retained Objective-C object owned by the caller.
                unsafe { (self.msg_void)(obj, self.sel_release) };
            }
        }
    }
}

enum PoolBackend {
    #[cfg(target_os = "macos")]
    Metal {
        rt: &'static objc::MetalRuntime,
        device: *mut c_void,
    },
    InMemory,
}

impl Drop for PoolBackend {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        if let PoolBackend::Metal { rt, device } = self {
            rt.release(*device);
            *device = std::ptr::null_mut();
        }
    }
}

// SAFETY: `MetalRuntime` is `Send + Sync`, and `MTLDevice` is thread-safe for buffer creation.
unsafe impl Send for PoolBackend {}
// SAFETY: `MTLDevice` is explicitly thread-safe in Metal for concurrent resource allocation.
unsafe impl Sync for PoolBackend {}

struct MetalBufferPoolInner {
    backend: PoolBackend,
    device_name: String,
    recommended_max_working_set_bytes: usize,
    budget_bytes: usize,
    used_bytes: AtomicUsize,
    unique_slabs: AtomicUsize,
    dedup_hits: AtomicU64,
    allocations: AtomicU64,
    releases: AtomicU64,
    slabs: Mutex<HashMap<ChunkSha256, Weak<MetalBufferHandle>>>,
}

impl MetalBufferPoolInner {
    fn try_reserve_budget(&self, bytes: usize) -> MetalResult<()> {
        let mut cur = self.used_bytes.load(Ordering::Acquire);
        loop {
            let next = cur.checked_add(bytes).ok_or(MetalError::OutOfMemory {
                requested_bytes: bytes,
                available_bytes: self.budget_bytes.saturating_sub(cur),
            })?;
            if next > self.budget_bytes {
                return Err(MetalError::OutOfMemory {
                    requested_bytes: bytes,
                    available_bytes: self.budget_bytes.saturating_sub(cur),
                });
            }
            match self.used_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Ok(()),
                Err(actual) => cur = actual,
            }
        }
    }

    fn alloc_backing(&self, alloc_len: usize, init: Option<&[u8]>) -> MetalResult<BufferBacking> {
        match &self.backend {
            #[cfg(target_os = "macos")]
            PoolBackend::Metal { rt, device } => {
                let (raw_buffer, contents) = match init {
                    Some(bytes) => rt.new_shared_buffer_with_bytes(*device, bytes, alloc_len)?,
                    None => rt.new_shared_buffer(*device, alloc_len)?,
                };
                let contents = NonNull::new(contents).ok_or(MetalError::AllocationFailed {
                    requested_bytes: alloc_len,
                })?;
                Ok(BufferBacking::Metal {
                    rt,
                    raw_buffer,
                    contents,
                })
            }
            PoolBackend::InMemory => {
                let mut vec = vec![0u8; alloc_len];
                if let Some(bytes) = init
                    && !bytes.is_empty()
                {
                    vec[..bytes.len()].copy_from_slice(bytes);
                }
                let boxed = vec.into_boxed_slice();
                let cap = boxed.len();
                let raw = Box::into_raw(boxed).cast::<u8>();
                let ptr = NonNull::new(raw).ok_or(MetalError::AllocationFailed {
                    requested_bytes: alloc_len,
                })?;
                Ok(BufferBacking::InMemory { ptr, cap })
            }
        }
    }
}

enum BufferBacking {
    #[cfg(target_os = "macos")]
    Metal {
        rt: &'static objc::MetalRuntime,
        raw_buffer: *mut c_void,
        contents: NonNull<u8>,
    },
    InMemory {
        ptr: NonNull<u8>,
        cap: usize,
    },
}

/// Owned handle to a unified-memory Metal buffer (`MTLResourceStorageModeShared`).
///
/// Automatically decrements the owning [`MetalBufferPool`]'s `used_bytes` and releases the
/// underlying `MTLBuffer` (or in-memory backing) when the final `Arc<MetalBufferHandle>` drops.
pub struct MetalBufferHandle {
    backing: BufferBacking,
    io_lock: RwLock<()>,
    logical_len: usize,
    allocated_bytes: usize,
    sha256: Option<ChunkSha256>,
    pool: Arc<MetalBufferPoolInner>,
}

// SAFETY: Shared-mode `MTLBuffer` and heap-allocated `InMemory` backing have stable addresses
// across threads; callers synchronize CPU/GPU access via `MetalContext::sync()`, and safe CPU
// read/write helpers synchronize via `io_lock`.
unsafe impl Send for MetalBufferHandle {}
// SAFETY: Concurrent CPU access via safe `read_bytes`/`write_bytes`/`copy_from_handle`/`zero_range`
// is synchronized by `io_lock` (read-shared / write-exclusive), and raw-pointer GPU accesses are
// externally synchronized via `MetalContext::sync()`.
unsafe impl Sync for MetalBufferHandle {}

impl fmt::Debug for MetalBufferHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalBufferHandle")
            .field("logical_len", &self.logical_len)
            .field("allocated_bytes", &self.allocated_bytes)
            .field("content_addressed", &self.sha256.is_some())
            .finish()
    }
}

impl MetalBufferHandle {
    /// Logical byte length requested by the caller.
    #[inline]
    pub fn len(&self) -> usize {
        self.logical_len
    }

    /// Returns `true` if `logical_len == 0`.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.logical_len == 0
    }

    /// Physical 256B-aligned byte footprint charged against the pool's working-set budget.
    #[inline]
    pub fn allocated_bytes(&self) -> usize {
        self.allocated_bytes
    }

    /// Content-addressed chunk SHA-256 digest if allocated via [`MetalBufferPool::get_or_alloc_chunk`].
    #[inline]
    pub fn sha256(&self) -> Option<ChunkSha256> {
        self.sha256
    }

    /// Raw `id<MTLBuffer>` pointer for Metal command encoding (`null` on in-memory test pools).
    #[inline]
    pub fn raw_mtl_buffer(&self) -> *mut c_void {
        match &self.backing {
            #[cfg(target_os = "macos")]
            BufferBacking::Metal { raw_buffer, .. } => *raw_buffer,
            BufferBacking::InMemory { .. } => std::ptr::null_mut(),
        }
    }

    /// CPU-accessible unified-memory base pointer (`[MTLBuffer contents]`).
    #[inline]
    pub fn contents(&self) -> *mut u8 {
        match &self.backing {
            #[cfg(target_os = "macos")]
            BufferBacking::Metal { contents, .. } => contents.as_ptr(),
            BufferBacking::InMemory { ptr, .. } => ptr.as_ptr(),
        }
    }

    /// Safe bounds-checked read from unified memory into `dst`.
    ///
    /// Callers must ensure any in-flight GPU work writing to this buffer has completed first.
    pub fn read_bytes(&self, offset: usize, dst: &mut [u8]) -> MetalResult<()> {
        let end = offset
            .checked_add(dst.len())
            .ok_or(MetalError::Invalid("read_bytes offset overflow"))?;
        if end > self.allocated_bytes {
            return Err(MetalError::Invalid("read_bytes out of bounds"));
        }
        if dst.is_empty() {
            return Ok(());
        }
        let _guard = self.io_lock.read().unwrap_or_else(|e| e.into_inner());
        // SAFETY: `offset + dst.len() <= self.allocated_bytes`, `_guard` prevents concurrent CPU
        // writers, and `dst` is a distinct host slice that does not overlap this allocation.
        unsafe {
            std::ptr::copy_nonoverlapping(self.contents().add(offset), dst.as_mut_ptr(), dst.len());
        }
        Ok(())
    }

    /// Safe bounds-checked write from `src` into unified memory.
    ///
    /// Callers must ensure no in-flight GPU work is concurrently reading or writing `[offset..end)`.
    pub fn write_bytes(&self, offset: usize, src: &[u8]) -> MetalResult<()> {
        let end = offset
            .checked_add(src.len())
            .ok_or(MetalError::Invalid("write_bytes offset overflow"))?;
        if end > self.allocated_bytes {
            return Err(MetalError::Invalid("write_bytes out of bounds"));
        }
        if src.is_empty() {
            return Ok(());
        }
        let _guard = self.io_lock.write().unwrap_or_else(|e| e.into_inner());
        // SAFETY: `offset + src.len() <= self.allocated_bytes`, `_guard` grants exclusive CPU
        // access, and `src` is a distinct host slice that does not overlap this allocation.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), self.contents().add(offset), src.len());
        }
        Ok(())
    }

    /// Safe bounds-checked copy between two unified-memory handles (handles self-aliasing via
    /// `ptr::copy` and deadlock-free address-ordered locking).
    pub fn copy_from_handle(
        &self,
        dst_offset: usize,
        src: &MetalBufferHandle,
        src_offset: usize,
        len: usize,
    ) -> MetalResult<()> {
        let dst_end = dst_offset
            .checked_add(len)
            .ok_or(MetalError::Invalid("copy_from_handle dst overflow"))?;
        let src_end = src_offset
            .checked_add(len)
            .ok_or(MetalError::Invalid("copy_from_handle src overflow"))?;
        if dst_end > self.allocated_bytes || src_end > src.allocated_bytes {
            return Err(MetalError::Invalid("copy_from_handle out of bounds"));
        }
        if len == 0 {
            return Ok(());
        }
        let self_addr = (self as *const MetalBufferHandle) as usize;
        let src_addr = (src as *const MetalBufferHandle) as usize;
        if self_addr == src_addr {
            let _dst_guard = self.io_lock.write().unwrap_or_else(|e| e.into_inner());
            // SAFETY: Both ranges lie within `self.allocated_bytes`; `_dst_guard` provides
            // exclusive CPU access and `ptr::copy` supports overlapping regions.
            unsafe {
                std::ptr::copy(
                    src.contents().add(src_offset),
                    self.contents().add(dst_offset),
                    len,
                );
            }
        } else if self_addr < src_addr {
            let _dst_guard = self.io_lock.write().unwrap_or_else(|e| e.into_inner());
            let _src_guard = src.io_lock.read().unwrap_or_else(|e| e.into_inner());
            // SAFETY: Both ranges are in-bounds and locked in ascending address order (dst
            // exclusive, src shared).
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.contents().add(src_offset),
                    self.contents().add(dst_offset),
                    len,
                );
            }
        } else {
            let _src_guard = src.io_lock.read().unwrap_or_else(|e| e.into_inner());
            let _dst_guard = self.io_lock.write().unwrap_or_else(|e| e.into_inner());
            // SAFETY: Both ranges are in-bounds and locked in ascending address order (src shared,
            // dst exclusive).
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.contents().add(src_offset),
                    self.contents().add(dst_offset),
                    len,
                );
            }
        }
        Ok(())
    }

    /// Zero-fill `[offset..offset + len)` in unified memory.
    pub fn zero_range(&self, offset: usize, len: usize) -> MetalResult<()> {
        let end = offset
            .checked_add(len)
            .ok_or(MetalError::Invalid("zero_range offset overflow"))?;
        if end > self.allocated_bytes {
            return Err(MetalError::Invalid("zero_range out of bounds"));
        }
        if len == 0 {
            return Ok(());
        }
        let _guard = self.io_lock.write().unwrap_or_else(|e| e.into_inner());
        // SAFETY: `[offset..end)` lies strictly within `self.allocated_bytes` and `_guard`
        // provides exclusive CPU access.
        unsafe {
            std::ptr::write_bytes(self.contents().add(offset), 0, len);
        }
        Ok(())
    }
}

impl Drop for MetalBufferHandle {
    fn drop(&mut self) {
        if let Some(sha) = self.sha256 {
            let mut map = self.pool.slabs.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = map.get(&sha)
                && existing.strong_count() == 0
            {
                map.remove(&sha);
            }
            drop(map);
            self.pool.unique_slabs.fetch_sub(1, Ordering::AcqRel);
        }

        match &mut self.backing {
            #[cfg(target_os = "macos")]
            BufferBacking::Metal { rt, raw_buffer, .. } => {
                rt.release(*raw_buffer);
                *raw_buffer = std::ptr::null_mut();
            }
            BufferBacking::InMemory { ptr, cap } => {
                let slice_ptr = std::ptr::slice_from_raw_parts_mut(ptr.as_ptr(), *cap);
                // SAFETY: `ptr` and `cap` came from `Box::into_raw` of a `Box<[u8]>` in
                // `alloc_backing` and are freed exactly once here in `Drop`.
                let _ = unsafe { Box::from_raw(slice_ptr) };
            }
        }

        self.pool
            .used_bytes
            .fetch_sub(self.allocated_bytes, Ordering::AcqRel);
        self.pool.releases.fetch_add(1, Ordering::AcqRel);
    }
}

/// Unified-memory Metal buffer pool budgeted against `MTLDevice.recommendedMaxWorkingSetSize`
/// with content-addressed [`ChunkSha256`] slab deduplication.
#[derive(Clone)]
pub struct MetalBufferPool {
    inner: Arc<MetalBufferPoolInner>,
}

impl fmt::Debug for MetalBufferPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalBufferPool")
            .field("device_name", &self.inner.device_name)
            .field("used_bytes", &self.used_bytes())
            .field("budget_bytes", &self.budget_bytes())
            .finish()
    }
}

impl MetalBufferPool {
    /// Open the system default Apple Silicon Metal GPU (`MTLCreateSystemDefaultDevice`) and
    /// create a unified-memory pool budgeted against `budget_override.unwrap_or(recommendedMaxWorkingSetSize)`.
    pub fn system_default(budget_override: Option<usize>) -> MetalResult<Self> {
        if budget_override == Some(0) {
            return Err(MetalError::Invalid(
                "Metal working-set budget must be non-zero",
            ));
        }
        #[cfg(target_os = "macos")]
        {
            let rt = objc::MetalRuntime::global()?;
            let device = rt.create_default_device()?;
            let device_name = rt.device_name(device);
            let recommended = rt.recommended_max_working_set_size(device);
            let budget_bytes = match budget_override {
                Some(limit) => {
                    if recommended > 0 {
                        limit.min(recommended)
                    } else {
                        limit
                    }
                }
                None => recommended.max(256 * 1024 * 1024),
            };
            Ok(Self {
                inner: Arc::new(MetalBufferPoolInner {
                    backend: PoolBackend::Metal { rt, device },
                    device_name,
                    recommended_max_working_set_bytes: recommended,
                    budget_bytes,
                    used_bytes: AtomicUsize::new(0),
                    unique_slabs: AtomicUsize::new(0),
                    dedup_hits: AtomicU64::new(0),
                    allocations: AtomicU64::new(0),
                    releases: AtomicU64::new(0),
                    slabs: Mutex::new(HashMap::new()),
                }),
            })
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = budget_override;
            Err(MetalError::Unavailable(
                "Metal GPU execution is only supported on macOS (Apple Silicon)".into(),
            ))
        }
    }

    /// Construct an in-memory unified-memory pool with an explicit `budget_bytes` cap.
    ///
    /// Executes the exact same budget enforcement, alignment, and [`ChunkSha256`] deduplication
    /// state machine as live Metal without requiring macOS hardware (used for cross-platform unit
    /// tests on Linux and CI).
    pub fn new_in_memory(budget_bytes: usize) -> Self {
        Self {
            inner: Arc::new(MetalBufferPoolInner {
                backend: PoolBackend::InMemory,
                device_name: "InMemoryMetalMock".to_owned(),
                recommended_max_working_set_bytes: budget_bytes,
                budget_bytes,
                used_bytes: AtomicUsize::new(0),
                unique_slabs: AtomicUsize::new(0),
                dedup_hits: AtomicU64::new(0),
                allocations: AtomicU64::new(0),
                releases: AtomicU64::new(0),
                slabs: Mutex::new(HashMap::new()),
            }),
        }
    }

    /// Human-readable device name (`MTLDevice.name`).
    #[inline]
    pub fn device_name(&self) -> &str {
        &self.inner.device_name
    }

    /// Raw `id<MTLDevice>` handle (`null` on in-memory pools).
    #[inline]
    pub fn raw_mtl_device(&self) -> *mut c_void {
        match &self.inner.backend {
            #[cfg(target_os = "macos")]
            PoolBackend::Metal { device, .. } => *device,
            PoolBackend::InMemory => std::ptr::null_mut(),
        }
    }

    /// Hardware-reported `MTLDevice.recommendedMaxWorkingSetSize` in bytes.
    #[inline]
    pub fn recommended_max_working_set_bytes(&self) -> usize {
        self.inner.recommended_max_working_set_bytes
    }

    /// Hard working-set budget in bytes enforced by this pool.
    #[inline]
    pub fn budget_bytes(&self) -> usize {
        self.inner.budget_bytes
    }

    /// Current live unified-memory bytes allocated from this pool.
    #[inline]
    pub fn used_bytes(&self) -> usize {
        self.inner.used_bytes.load(Ordering::Acquire)
    }

    /// Remaining working-set headroom in bytes (`budget_bytes - used_bytes`).
    #[inline]
    pub fn available_bytes(&self) -> usize {
        self.inner
            .budget_bytes
            .saturating_sub(self.used_bytes())
    }

    /// Snapshot current pool statistics.
    pub fn stats(&self) -> MetalPoolStats {
        MetalPoolStats {
            used_bytes: self.used_bytes(),
            budget_bytes: self.inner.budget_bytes,
            unique_slabs: self.inner.unique_slabs.load(Ordering::Acquire),
            dedup_hits: self.inner.dedup_hits.load(Ordering::Acquire),
            allocations: self.inner.allocations.load(Ordering::Acquire),
            releases: self.inner.releases.load(Ordering::Acquire),
        }
    }

    /// Allocate a zero-initialized shared unified-memory buffer of `len` logical bytes.
    pub fn alloc(&self, len: usize) -> MetalResult<Arc<MetalBufferHandle>> {
        let allocated_bytes = align_up_metal(len).ok_or(MetalError::Invalid(
            "Metal buffer allocation size overflow",
        ))?;
        self.inner.try_reserve_budget(allocated_bytes)?;
        let backing = match self.inner.alloc_backing(allocated_bytes, None) {
            Ok(b) => b,
            Err(err) => {
                self.inner
                    .used_bytes
                    .fetch_sub(allocated_bytes, Ordering::AcqRel);
                return Err(err);
            }
        };
        self.inner.allocations.fetch_add(1, Ordering::AcqRel);
        Ok(Arc::new(MetalBufferHandle {
            backing,
            io_lock: RwLock::new(()),
            logical_len: len,
            allocated_bytes,
            sha256: None,
            pool: Arc::clone(&self.inner),
        }))
    }

    /// Allocate a shared unified-memory buffer initialized from `bytes`.
    pub fn alloc_with_bytes(&self, bytes: &[u8]) -> MetalResult<Arc<MetalBufferHandle>> {
        let allocated_bytes = align_up_metal(bytes.len()).ok_or(MetalError::Invalid(
            "Metal buffer allocation size overflow",
        ))?;
        self.inner.try_reserve_budget(allocated_bytes)?;
        let backing = match self.inner.alloc_backing(allocated_bytes, Some(bytes)) {
            Ok(b) => b,
            Err(err) => {
                self.inner
                    .used_bytes
                    .fetch_sub(allocated_bytes, Ordering::AcqRel);
                return Err(err);
            }
        };
        self.inner.allocations.fetch_add(1, Ordering::AcqRel);
        Ok(Arc::new(MetalBufferHandle {
            backing,
            io_lock: RwLock::new(()),
            logical_len: bytes.len(),
            allocated_bytes,
            sha256: None,
            pool: Arc::clone(&self.inner),
        }))
    }

    /// Acquire a content-addressed shared unified-memory buffer keyed by immutable `sha256`.
    ///
    /// Returns `(handle, deduplicated)`:
    /// - If a live buffer with matching `(sha256, bytes.len())` already exists in the pool,
    ///   returns `(existing, true)` with **0 extra bytes** charged against `used_bytes`.
    /// - Otherwise allocates a new shared buffer initialized with `bytes`, registers a `Weak`
    ///   reference in the dedup table, and returns `(handle, false)`.
    pub fn get_or_alloc_chunk(
        &self,
        sha256: ChunkSha256,
        bytes: &[u8],
    ) -> MetalResult<(Arc<MetalBufferHandle>, bool)> {
        // Fast path: check existing live handle under lock.
        {
            let mut map = self.inner.slabs.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = map.get(&sha256) {
                if let Some(handle) = existing.upgrade() {
                    if handle.logical_len == bytes.len() {
                        self.inner.dedup_hits.fetch_add(1, Ordering::AcqRel);
                        return Ok((handle, true));
                    }
                } else {
                    map.remove(&sha256);
                }
            }
        }

        // Slow path: allocate outside lock so unrelated chunk lookups never stall.
        let allocated_bytes = align_up_metal(bytes.len()).ok_or(MetalError::Invalid(
            "Metal chunk allocation size overflow",
        ))?;
        self.inner.try_reserve_budget(allocated_bytes)?;
        let backing = match self.inner.alloc_backing(allocated_bytes, Some(bytes)) {
            Ok(b) => b,
            Err(err) => {
                self.inner
                    .used_bytes
                    .fetch_sub(allocated_bytes, Ordering::AcqRel);
                return Err(err);
            }
        };

        let mut map = self.inner.slabs.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = map.get(&sha256)
            && let Some(winner) = existing.upgrade()
            && winner.logical_len == bytes.len()
        {
            drop(map);
            // Drop our redundant allocation cleanly (with `sha256: None` so we don't decrement
            // `unique_slabs` or touch `winner`'s map entry).
            self.inner.allocations.fetch_add(1, Ordering::AcqRel);
            let redundant = MetalBufferHandle {
                backing,
                io_lock: RwLock::new(()),
                logical_len: bytes.len(),
                allocated_bytes,
                sha256: None,
                pool: Arc::clone(&self.inner),
            };
            drop(redundant);
            self.inner.dedup_hits.fetch_add(1, Ordering::AcqRel);
            return Ok((winner, true));
        }

        let handle = Arc::new(MetalBufferHandle {
            backing,
            io_lock: RwLock::new(()),
            logical_len: bytes.len(),
            allocated_bytes,
            sha256: Some(sha256),
            pool: Arc::clone(&self.inner),
        });
        map.insert(sha256, Arc::downgrade(&handle));
        drop(map);

        self.inner.unique_slabs.fetch_add(1, Ordering::AcqRel);
        self.inner.allocations.fetch_add(1, Ordering::AcqRel);
        Ok((handle, false))
    }

    /// Check whether a live content-addressed buffer exists for `(sha256, len)`.
    pub fn contains_chunk(&self, sha256: &ChunkSha256, len: usize) -> bool {
        let map = self.inner.slabs.lock().unwrap_or_else(|e| e.into_inner());
        map.get(sha256)
            .and_then(Weak::upgrade)
            .is_some_and(|h| h.logical_len == len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_accounting_and_oom_enforcement() {
        let pool = MetalBufferPool::new_in_memory(1024);
        assert_eq!(pool.budget_bytes(), 1024);
        assert_eq!(pool.used_bytes(), 0);
        assert_eq!(pool.available_bytes(), 1024);

        let b1 = pool.alloc(300).unwrap();
        assert_eq!(b1.len(), 300);
        assert_eq!(b1.allocated_bytes(), 512);
        assert_eq!(pool.used_bytes(), 512);
        assert_eq!(pool.available_bytes(), 512);

        let b2 = pool.alloc(512).unwrap();
        assert_eq!(pool.used_bytes(), 1024);
        assert_eq!(pool.available_bytes(), 0);

        let err = pool.alloc(1).unwrap_err();
        assert!(matches!(
            err,
            MetalError::OutOfMemory {
                requested_bytes: 256,
                available_bytes: 0
            }
        ));

        drop(b1);
        assert_eq!(pool.used_bytes(), 512);
        assert_eq!(pool.available_bytes(), 512);

        let b3 = pool.alloc(256).unwrap();
        assert_eq!(pool.used_bytes(), 768);
        drop(b2);
        drop(b3);

        let stats = pool.stats();
        assert_eq!(stats.used_bytes, 0);
        assert_eq!(stats.allocations, 3);
        assert_eq!(stats.releases, 3);
    }

    #[test]
    fn content_addressed_chunk_deduplication_and_release() {
        let pool = MetalBufferPool::new_in_memory(1024);
        let sha_a = [0xAAu8; 32];
        let sha_b = [0xBBu8; 32];
        let data_a = vec![42u8; 400];
        let data_b = vec![7u8; 400];

        let (h1, dedup1) = pool.get_or_alloc_chunk(sha_a, &data_a).unwrap();
        assert!(!dedup1);
        assert_eq!(pool.used_bytes(), 512);
        assert_eq!(h1.sha256(), Some(sha_a));
        assert!(pool.contains_chunk(&sha_a, 400));

        // Second request with the exact same SHA-256 aliases the same unified buffer (0 extra bytes).
        let (h2, dedup2) = pool.get_or_alloc_chunk(sha_a, &data_a).unwrap();
        assert!(dedup2);
        assert!(Arc::ptr_eq(&h1, &h2));
        assert_eq!(pool.used_bytes(), 512);

        // Even with only 512 B left, a third alias succeeds without hitting OOM.
        let (h3, dedup3) = pool.get_or_alloc_chunk(sha_a, &data_a).unwrap();
        assert!(dedup3);
        assert!(Arc::ptr_eq(&h1, &h3));

        // A distinct SHA-256 allocates its own 512 B slab, filling the 1024 B budget.
        let (hb, dedup_b) = pool.get_or_alloc_chunk(sha_b, &data_b).unwrap();
        assert!(!dedup_b);
        assert_eq!(pool.used_bytes(), 1024);
        assert_eq!(pool.stats().unique_slabs, 2);
        assert_eq!(pool.stats().dedup_hits, 2);

        // Dropping h1 and h2 keeps sha_a alive via h3.
        drop(h1);
        drop(h2);
        assert!(pool.contains_chunk(&sha_a, 400));
        assert_eq!(pool.used_bytes(), 1024);

        // Dropping final alias h3 frees sha_a and returns its 512 B budget.
        drop(h3);
        assert!(!pool.contains_chunk(&sha_a, 400));
        assert_eq!(pool.used_bytes(), 512);
        assert_eq!(pool.stats().unique_slabs, 1);

        drop(hb);
        assert_eq!(pool.used_bytes(), 0);
        assert_eq!(pool.stats().unique_slabs, 0);
        assert_eq!(pool.stats().allocations, 2);
        assert_eq!(pool.stats().releases, 2);
    }

    #[test]
    fn read_write_copy_and_bounds_checks() {
        let pool = MetalBufferPool::new_in_memory(4096);
        let src = pool.alloc_with_bytes(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        let dst = pool.alloc(16).unwrap();

        let mut out = [0u8; 8];
        src.read_bytes(0, &mut out).unwrap();
        assert_eq!(out, [1, 2, 3, 4, 5, 6, 7, 8]);

        dst.copy_from_handle(4, &src, 2, 4).unwrap();
        let mut out2 = [0u8; 8];
        dst.read_bytes(2, &mut out2).unwrap();
        assert_eq!(out2, [0, 0, 3, 4, 5, 6, 0, 0]);

        dst.write_bytes(0, &[9, 9]).unwrap();
        dst.zero_range(1, 5).unwrap();
        let mut out3 = [0u8; 8];
        dst.read_bytes(0, &mut out3).unwrap();
        assert_eq!(out3, [9, 0, 0, 0, 0, 0, 5, 6]);

        assert!(src.read_bytes(src.allocated_bytes(), &mut [0u8; 1]).is_err());
        assert!(dst.write_bytes(dst.allocated_bytes(), &[1u8]).is_err());
    }

    #[test]
    fn concurrent_chunk_dedup_race_preserves_exact_budget() {
        let pool = MetalBufferPool::new_in_memory(16 * 1024);
        let sha = [0x5Cu8; 32];
        let payload = Arc::new(vec![0x7Eu8; 512]);
        let mut threads = Vec::new();
        for _ in 0..8 {
            let p = pool.clone();
            let data = Arc::clone(&payload);
            threads.push(std::thread::spawn(move || {
                p.get_or_alloc_chunk(sha, &data).unwrap().0
            }));
        }
        let handles: Vec<Arc<MetalBufferHandle>> =
            threads.into_iter().map(|t| t.join().unwrap()).collect();
        for h in &handles[1..] {
            assert!(Arc::ptr_eq(&handles[0], h));
        }
        assert_eq!(pool.used_bytes(), 512);
        assert_eq!(pool.stats().unique_slabs, 1);
        drop(handles);
        assert_eq!(pool.used_bytes(), 0);
        assert_eq!(pool.stats().unique_slabs, 0);
    }

    #[test]
    fn zero_budget_rejected_and_concurrent_copy_deadlock_free() {
        assert_eq!(
            MetalBufferPool::system_default(Some(0)).unwrap_err(),
            MetalError::Invalid("Metal working-set budget must be non-zero")
        );
        let pool = MetalBufferPool::new_in_memory(4096);
        let a = pool.alloc_with_bytes(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        let b = pool.alloc_with_bytes(&[8, 7, 6, 5, 4, 3, 2, 1]).unwrap();
        // Self-copy with overlap must succeed without deadlock.
        a.copy_from_handle(2, &a, 0, 4).unwrap();
        let mut out = [0u8; 8];
        a.read_bytes(0, &mut out).unwrap();
        assert_eq!(out, [1, 2, 1, 2, 3, 4, 7, 8]);

        // Opposite-direction concurrent copies must not deadlock.
        let a1 = Arc::clone(&a);
        let b1 = Arc::clone(&b);
        let t1 = std::thread::spawn(move || {
            for _ in 0..64 {
                a1.copy_from_handle(0, &b1, 0, 8).unwrap();
            }
        });
        let a2 = Arc::clone(&a);
        let b2 = Arc::clone(&b);
        let t2 = std::thread::spawn(move || {
            for _ in 0..64 {
                b2.copy_from_handle(0, &a2, 0, 8).unwrap();
            }
        });
        t1.join().unwrap();
        t2.join().unwrap();
    }
}
