//! Each GPU's memory class from the CUDA driver's device attributes (`libcuda.so.1`,
//! `nvcuda.dll`, opened at run time), and whether a process can open it at all.
#![allow(unsafe_code)]
use super::MemoryClass;
use libloading::Library;
use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};

const INTEGRATED: c_int = 18;
const PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES: c_int = 100;

#[cfg(windows)]
const LIBRARY: &str = "nvcuda.dll";
#[cfg(not(windows))]
const LIBRARY: &str = "libcuda.so.1";

/// What a process that opened the CUDA driver found of the GPUs at `bus_ids`, in their order: each one's memory class
/// (integrated → `Unified`, else pageable memory through the host's page tables → `Coherent`, else `Discrete`; `None` when an
/// attribute isn't answered). With `contexts` each GPU's primary context is also made current, given 1 MiB and released: the
/// whole path a run's executor takes into the driver. An error names what the driver refused.
///
/// It initializes CUDA in the calling process, whose exit then passes through the driver: Engine runs it in a process of its
/// own (`engine probe-gpus`), never in itself (cl-977: an engine that had only initialized CUDA could not exit, its last
/// thread waiting in the driver's UVM teardown).
pub fn open(bus_ids: &[String], contexts: bool) -> Result<Vec<Option<MemoryClass>>, String> {
    type Init = unsafe extern "C" fn(c_uint) -> c_int;
    type ByBusId = unsafe extern "C" fn(*mut c_int, *const c_char) -> c_int;
    type Attribute = unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int;
    type Retain = unsafe extern "C" fn(*mut *mut c_void, c_int) -> c_int;
    type Release = unsafe extern "C" fn(c_int) -> c_int;
    type SetCurrent = unsafe extern "C" fn(*mut c_void) -> c_int;
    type Alloc = unsafe extern "C" fn(*mut u64, usize) -> c_int;
    type Free = unsafe extern "C" fn(u64) -> c_int;
    type Name = unsafe extern "C" fn(c_int, *mut *const c_char) -> c_int;
    // SAFETY: the CUDA driver library, loaded by its documented name.
    let library = unsafe { Library::new(LIBRARY) }.map_err(|e| format!("no CUDA driver ({LIBRARY}): {e}"))?;
    macro_rules! symbol {
        ($lib:expr, $ty:ty, $name:literal) => {
            // SAFETY: the driver API's exported signature (cuda.h) for that symbol, copied out as a plain fn pointer.
            unsafe { $lib.get::<$ty>(concat!($name, "\0").as_bytes()) }
                .map(|s| *s)
                .map_err(|_| format!("the CUDA driver has no {}", $name))
        };
    }
    let (init, by_bus_id, attribute) = (
        symbol!(library, Init, "cuInit")?,
        symbol!(library, ByBusId, "cuDeviceGetByPCIBusId")?,
        symbol!(library, Attribute, "cuDeviceGetAttribute")?,
    );
    let name = symbol!(library, Name, "cuGetErrorName").ok();
    let said = |op: &str, code: c_int| {
        let mut text: *const c_char = std::ptr::null();
        // SAFETY: an out-param the driver points at a static string, or leaves null.
        let known = name.is_some_and(|name| unsafe { name(code, &mut text) } == 0 && !text.is_null());
        // SAFETY: a NUL-terminated string the driver owns for the process's life.
        let text = if known { unsafe { CStr::from_ptr(text) }.to_string_lossy().into_owned() } else { format!("error {code}") };
        format!("{op}: {text}")
    };
    // SAFETY: cuInit takes flags 0.
    match unsafe { init(0) } {
        0 => {}
        code => return Err(said("cuInit", code)),
    }
    // The driver stays loaded: it registered exit handlers inside itself at cuInit, so it must
    // never be dlclosed even if a subsequent symbol lookup, device query, or context check fails.
    let library: &'static Library = Box::leak(Box::new(library));
    let mut classes = Vec::with_capacity(bus_ids.len());
    for bus_id in bus_ids {
        let id = CString::new(bus_id.as_str()).map_err(|_| format!("bus id {bus_id:?}"))?;
        let mut device: c_int = 0;
        // SAFETY: an out-param and a NUL-terminated string that outlives the call.
        match unsafe { by_bus_id(&mut device, id.as_ptr()) } {
            0 => {}
            code => return Err(said(&format!("GPU {bus_id}"), code)),
        }
        let has = |attr: c_int| read(attribute, device, attr);
        classes.push(match (has(INTEGRATED), has(PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES)) {
            (Some(true), _) => Some(MemoryClass::Unified),
            (Some(false), Some(true)) => Some(MemoryClass::Coherent),
            (Some(false), Some(false)) => Some(MemoryClass::Discrete),
            _ => None,
        });
        if contexts {
            let (retain, release, current) = (
                symbol!(library, Retain, "cuDevicePrimaryCtxRetain")?,
                symbol!(library, Release, "cuDevicePrimaryCtxRelease_v2")?,
                symbol!(library, SetCurrent, "cuCtxSetCurrent")?,
            );
            let (alloc, free) = (
                symbol!(library, Alloc, "cuMemAlloc_v2")?,
                symbol!(library, Free, "cuMemFree_v2")?,
            );
            let checked = |op: &str, code: c_int| match code {
                0 => Ok(()),
                code => Err(said(&format!("GPU {bus_id}: {op}"), code)),
            };
            let (mut context, mut memory): (*mut c_void, u64) = (std::ptr::null_mut(), 0);
            // SAFETY: out-params the driver fills, on the device it named; the memory is freed and the context released
            // before the next GPU.
            unsafe {
                checked("cuDevicePrimaryCtxRetain", retain(&mut context, device))?;
                checked("cuCtxSetCurrent", current(context))?;
                checked("cuMemAlloc", alloc(&mut memory, 1 << 20))?;
                checked("cuMemFree", free(memory))?;
                checked("cuCtxSetCurrent", current(std::ptr::null_mut()))?;
                checked("cuDevicePrimaryCtxRelease", release(device))?;
            }
        }
    }
    Ok(classes)
}

fn read(
    attribute: unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int,
    device: c_int,
    attr: c_int,
) -> Option<bool> {
    let mut value: c_int = 0;
    // SAFETY: an out-param for a device the driver just named.
    (unsafe { attribute(&mut value, attr, device) } == 0).then_some(value != 0)
}

/// Probe cuDNN 9 presence and version (`cudnnGetVersion()`) without initializing CUDA,
/// checking `search_dirs` (Cozy sidecar directories) first, then the OS loader and standard
/// system library directories. Returns `Some((major, minor, patch))` for cuDNN >= 9.0.0.
pub fn probe_cudnn_version(search_dirs: &[&std::path::Path]) -> Option<(usize, usize, usize)> {
    type GetVersion = unsafe extern "C" fn() -> usize;
    #[cfg(windows)]
    let lib_name = "cudnn64_9.dll";
    #[cfg(not(windows))]
    let lib_name = "libcudnn.so.9";

    let mut candidates: Vec<std::path::PathBuf> =
        search_dirs.iter().map(|d| d.join(lib_name)).collect();
    candidates.push(std::path::PathBuf::from(lib_name));
    #[cfg(windows)]
    if let Some(cuda) = std::env::var_os("CUDA_PATH")
        .filter(|v| !v.is_empty())
        .map(std::path::PathBuf::from)
    {
        candidates.push(cuda.join("bin").join("x64").join(lib_name));
        candidates.push(cuda.join("bin").join(lib_name));
    }
    #[cfg(not(windows))]
    for dir in [
        "/usr/lib/x86_64-linux-gnu",
        "/usr/lib/aarch64-linux-gnu",
        "/usr/local/cuda/lib64",
    ] {
        candidates.push(std::path::Path::new(dir).join(lib_name));
    }

    for path in &candidates {
        let lib = {
            #[cfg(windows)]
            {
                if path.is_absolute() {
                    // SAFETY: Read-only probe of cuDNN 9 DLL with sibling DLL resolution.
                    unsafe {
                        libloading::os::windows::Library::load_with_flags(
                            path,
                            libloading::os::windows::LOAD_WITH_ALTERED_SEARCH_PATH,
                        )
                        .map(Library::from)
                    }
                } else {
                    // SAFETY: Read-only probe of cuDNN 9 DLL by bare name.
                    unsafe { Library::new(path) }
                }
            }
            #[cfg(not(windows))]
            {
                // SAFETY: Read-only probe of cuDNN 9 shared library for `cudnnGetVersion()`.
                unsafe { Library::new(path) }
            }
        };
        let Ok(lib) = lib else {
            continue;
        };
        // SAFETY: `cudnnGetVersion` is a zero-arg pure C getter returning `major*10000 + minor*100 + patch`.
        if let Ok(get_ver) = unsafe { lib.get::<GetVersion>(b"cudnnGetVersion\0") } {
            // SAFETY: Calling the verified zero-arg `cudnnGetVersion` C symbol.
            let v = unsafe { get_ver() };
            if v >= 90000 {
                return Some((v / 10000, (v % 10000) / 100, v % 100));
            }
        }
    }
    None
}
