//! C-ABI parameter descriptors, kernel entrypoint function-pointer signatures, and dynamic
//! sidecar loader for Cozy's precompiled CUDA kernel bundles (`crates/strassen-kernels/csrc/`).
//!
//! All C-ABI structs, `Fn*` signatures, `RawKernelTable`, sub-bundles, `SIDECAR_ABI_VERSION`,
//! `SIDECAR_SCHEMA_HASH`, and `required_sidecar_symbols_for` are generated at build time from
//! `crates/strassen-kernels/kernels.toml` (`cr-403`).

#![allow(unsafe_code)]

use std::ffi::{c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::RwLock;

#[cfg(feature = "cuda")]
use libloading::Library;

use crate::{Error, Result};

/// Provenance of a [`LoadedSidecarIdentity`] observation (`cl-1446`, `#5159`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SidecarIdentitySource {
    /// Actually `dlopen`'d, digest-verified, ABI/schema/target/slot-validated live handle loaded
    /// into this process via [`KernelSidecarBundle::load_for_arch`].
    LoadedHandle,
    /// On-disk byte digest inspection only (no live `dlopen` handle and no verified ABI schema).
    DiskProbe,
}

/// Runtime identity observed from a kernel sidecar file (`cl-1446`).
///
/// [`loaded_sidecar_identity`] ONLY ever returns [`SidecarIdentitySource::LoadedHandle`] entries
/// with verified `schema_hash: Some(_)` and `built_sm: Some(_)`, recorded strictly AFTER digest
/// verification, `dlopen`, `validate_sidecar_abi_version`, `validate_sidecar_schema_hash`,
/// `validate_sidecar_built_target`, and `validate_required_slots` ALL succeed.
///
/// [`probe_sidecar_identity`] performs on-disk SHA-256 hashing only and ALWAYS returns
/// [`SidecarIdentitySource::DiskProbe`] with `schema_hash: None` and `built_sm: None`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedSidecarIdentity {
    pub path: PathBuf,
    pub sha256: String,
    pub schema_hash: Option<u64>,
    pub built_sm: Option<crate::SmArch>,
    pub source: SidecarIdentitySource,
}

impl LoadedSidecarIdentity {
    /// Returns `true` strictly when this identity comes from an actually loaded, ABI-verified
    /// in-process handle (never from a disk-only digest probe).
    #[inline]
    pub fn is_loaded_handle(&self) -> bool {
        self.source == SidecarIdentitySource::LoadedHandle
            && self.schema_hash.is_some()
            && self.built_sm.is_some()
    }
}

static LOADED_SIDECAR_IDENTITY: RwLock<Option<LoadedSidecarIdentity>> = RwLock::new(None);

/// Return the identity of the kernel sidecar loaded via [`KernelSidecarBundle::load_for_arch`].
pub fn loaded_sidecar_identity() -> Option<LoadedSidecarIdentity> {
    LOADED_SIDECAR_IDENTITY.read().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Typed pre-`dlopen` kernel sidecar verification failures (`cl-1446`).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SidecarError {
    #[error(
        "sidecar SHA-256 digest mismatch for {} ({}): expected {expected}, got {actual} (refusing to dlopen unverified sidecar; sidecar_abi_mismatch)",
        path.display(),
        arch.as_str()
    )]
    DigestMismatch {
        path: PathBuf,
        arch: crate::SmArch,
        expected: String,
        actual: String,
    },
    #[error(
        "strict kernel pins enabled, but no compiled-in SHA-256 pin exists for ({target}, {}) while loading {} (sidecar_abi_mismatch)",
        arch.as_str(),
        path.display()
    )]
    MissingPin {
        path: PathBuf,
        target: &'static str,
        arch: crate::SmArch,
    },
    #[error(
        "strict kernel pins enabled, but target SM architecture could not be determined for {} (sidecar_abi_mismatch)",
        path.display()
    )]
    UnknownArch { path: PathBuf },
}

impl From<SidecarError> for crate::Error {
    fn from(err: SidecarError) -> Self {
        crate::Error::Kernel(err.to_string())
    }
}

/// Validated flattened `(outer, a_len, b_len, inner, extent)` geometry for
/// `tile_blend_linear_bf16` across arbitrary N-D contiguous layouts
/// (e.g. `[B, C, T, H, W]` or `[B, T, H, W, C]` along temporal, vertical, or horizontal axes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileBlendLinearDims {
    pub outer: i64,
    pub a_len: i64,
    pub b_len: i64,
    pub inner: i64,
    pub extent: i64,
}

impl TileBlendLinearDims {
    /// Validate `a_shape` and `b_shape` for linear seam blending along `axis` (`0..ndim`)
    /// with overlap `blend_extent` (clamped to `min(a_len, b_len)`).
    pub fn from_shapes(
        a_shape: &[usize],
        b_shape: &[usize],
        axis: usize,
        blend_extent: usize,
    ) -> Result<Self> {
        if a_shape.is_empty() || a_shape.len() != b_shape.len() {
            return Err(Error::Config(format!(
                "tile_blend_linear rank mismatch: a={a_shape:?}, b={b_shape:?}"
            )));
        }
        if axis >= a_shape.len() {
            return Err(Error::Config(format!(
                "tile_blend_linear axis {axis} out of range for rank {}",
                a_shape.len()
            )));
        }
        for (ax, (&da, &db)) in a_shape.iter().zip(b_shape.iter()).enumerate() {
            if ax != axis && da != db {
                return Err(Error::Config(format!(
                    "tile_blend_linear non-blend axis {ax} mismatch: a={a_shape:?}, b={b_shape:?}"
                )));
            }
        }
        let outer = a_shape[..axis]
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| Error::Config("tile_blend_linear outer product overflow".into()))?;
        let inner = a_shape[axis + 1..]
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| Error::Config("tile_blend_linear inner product overflow".into()))?;
        let a_len = a_shape[axis];
        let b_len = b_shape[axis];
        let extent = blend_extent.min(a_len).min(b_len);
        let to_i64 = |label: &str, v: usize| -> Result<i64> {
            i64::try_from(v).map_err(|_| {
                Error::Config(format!("tile_blend_linear {label}={v} exceeds i64::MAX"))
            })
        };
        Ok(Self {
            outer: to_i64("outer", outer)?,
            a_len: to_i64("a_len", a_len)?,
            b_len: to_i64("b_len", b_len)?,
            inner: to_i64("inner", inner)?,
            extent: to_i64("extent", extent)?,
        })
    }
}

/// Legacy C-ABI version probe signature (`kernels_abi_version`).
pub type FnCozyKernelsAbiVersion = unsafe extern "C" fn() -> u32;

/// CUDA Driver result code (`0 == CUDA_SUCCESS`).
pub type CuResult = c_int;
/// Opaque CUDA stream handle (`CUstream`).
pub type CuStream = *mut c_void;
/// Opaque CUDA module handle (`CUmodule`).
pub type CuModule = *mut c_void;
/// Opaque CUDA function handle (`CUfunction`).
pub type CuFunction = *mut c_void;

include!(concat!(env!("OUT_DIR"), "/abi_generated.rs"));

/// Single exported symbol per sidecar returning the static [`RawKernelTable`].
pub type FnKernelTable = unsafe extern "C" fn() -> *const RawKernelTable;

/// Dynamically loaded handle to a per-SM C-ABI kernel sidecar shared library
/// (`libstrassen_kernels_sm{80,86,89,90,100,103,120,121}.{so,dll}`).
///
/// All resolved function pointers are kept private and borrowed strictly through `&self`
/// accessors inside `strassen` so no function pointer can ever outlive the backing `Library`.
/// Loaded dynamic library paired with its open backing file descriptor (on Linux) so the
/// `/proc/self/fd/<fd>` path passed to `dlopen` can never be recycled and aliased in glibc's
/// `link_map` while this library remains loaded. Field order guarantees `dlclose` runs BEFORE
/// `close(fd)`.
#[cfg(feature = "cuda")]
struct OpenSidecarLib {
    lib: Library,
    _backing_file: Option<std::fs::File>,
}

#[cfg(feature = "cuda")]
pub struct KernelSidecarBundle {
    _lib: OpenSidecarLib,
    built_sm: crate::SmArch,
    sha256: String,
    schema_hash: u64,
    elementwise: Option<StrassenElementwiseBundle>,
    cudnn: Option<StrassenCudnnBundle>,
    ltx_ops: Option<StrassenLtxOpsBundle>,
    conv_vae: Option<StrassenConvVaeBundle>,
    vae_3d: Option<StrassenVae3dBundle>,
    audio_f32: Option<StrassenAudioF32Bundle>,
    ggml: Option<StrassenGgmlBundle>,
    attn_sol: StrassenAttnSolBundle,
    quant: StrassenQuantOpsBundle,
}

/// Validate the required `kernel_table` ABI version reported by a loaded sidecar.
#[cfg(any(feature = "cuda", test))]
fn validate_sidecar_abi_version(version: Option<u32>, path: &Path) -> Result<u32> {
    match version {
        Some(v) if v == SIDECAR_ABI_VERSION => Ok(v),
        Some(v) => Err(Error::Kernel(format!(
            "sidecar ABI mismatch for {}: expected v{SIDECAR_ABI_VERSION}, got v{v}",
            path.display()
        ))),
        None => Err(Error::Kernel(format!(
            "sidecar {} is missing required `kernel_table` export (expected v{SIDECAR_ABI_VERSION})",
            path.display()
        ))),
    }
}

/// Validate the deterministic 64-bit FNV-1a schema hash reported by a loaded sidecar.
#[cfg(any(feature = "cuda", test))]
fn validate_sidecar_schema_hash(schema_hash: u64, path: &Path) -> Result<()> {
    if schema_hash == SIDECAR_SCHEMA_HASH {
        Ok(())
    } else {
        Err(Error::Kernel(format!(
            "sidecar ABI schema_hash mismatch for {}: expected 0x{SIDECAR_SCHEMA_HASH:016x}, got 0x{schema_hash:016x}",
            path.display()
        )))
    }
}

/// Validate the compiled `(built_sm, built_os)` header reported by a loaded sidecar.
#[cfg(any(feature = "cuda", test))]
fn validate_sidecar_built_target(
    built_sm: u32,
    built_os: u32,
    expected_arch: Option<crate::SmArch>,
    expected_is_windows: bool,
    path: &Path,
) -> Result<crate::SmArch> {
    let expected_os = if expected_is_windows {
        SIDECAR_TARGET_OS_WINDOWS
    } else {
        SIDECAR_TARGET_OS_LINUX
    };
    if built_os != expected_os {
        return Err(Error::Kernel(format!(
            "sidecar target OS mismatch for {}: expected os_code={expected_os}, got {built_os}",
            path.display()
        )));
    }
    let Some(actual_arch) = crate::SmArch::from_sm_code(built_sm) else {
        return Err(Error::Kernel(format!(
            "sidecar {} reports unsupported compiled SM architecture sm_{built_sm}",
            path.display()
        )));
    };
    if let Some(expected) = expected_arch
        && actual_arch != expected
    {
        return Err(Error::Kernel(format!(
            "sidecar SM architecture mismatch for {}: expected {} (sm_{}), got {} (sm_{built_sm})",
            path.display(),
            expected.as_str(),
            expected.sm_code(),
            actual_arch.as_str(),
        )));
    }
    Ok(actual_arch)
}

/// Resolve the single exported `kernel_table()` symbol from `lib`, validate its `abi_version`,
/// `struct_size`, `schema_hash`, `(built_sm, built_os)`, and required non-null function slots,
/// and copy the function-pointer table by value.
#[cfg(feature = "cuda")]
fn load_raw_kernel_table(
    lib: &Library,
    path: &Path,
    expected_arch: Option<crate::SmArch>,
) -> Result<(RawKernelTable, crate::SmArch)> {
    // SAFETY: `kernel_table` is the sole public `extern "C"` symbol exported by every
    // `crates/strassen-kernels/` sidecar (`kernel_table.hpp`), returning a pointer to a static
    // `KernelTable` struct whose 24-byte header is
    // `(abi_version: u32, struct_size: u32, schema_hash: u64, built_sm: u32, built_os: u32)`.
    let ptr = unsafe {
        let Ok(func) = lib.get::<FnKernelTable>(b"kernel_table\0") else {
            return Err(Error::Kernel(format!(
                "sidecar {} is missing required `kernel_table` export (expected v{SIDECAR_ABI_VERSION})",
                path.display()
            )));
        };
        func()
    };
    if ptr.is_null() {
        return Err(Error::Kernel(format!(
            "sidecar {} returned null from `kernel_table()`",
            path.display()
        )));
    }
    // SAFETY: `ptr` is non-null and points to the static `KernelTable` header `(abi_version, struct_size)`
    // in `lib`; we validate `abi_version` and `struct_size` before reading `schema_hash` or the full table.
    let (abi_version, struct_size) = unsafe {
        (
            std::ptr::addr_of!((*ptr).abi_version).read(),
            std::ptr::addr_of!((*ptr).struct_size).read(),
        )
    };
    validate_sidecar_abi_version(Some(abi_version), path)?;
    let expected_size = std::mem::size_of::<RawKernelTable>();
    if (struct_size as usize) != expected_size {
        return Err(Error::Kernel(format!(
            "sidecar ABI struct_size mismatch for {}: expected {expected_size} bytes, got {struct_size} bytes",
            path.display()
        )));
    }
    // SAFETY: `abi_version == SIDECAR_ABI_VERSION` (v3+) and `struct_size == size_of::<RawKernelTable>()`,
    // so `schema_hash`, `built_sm`, and `built_os` at offsets 8..24 are valid to read.
    let (schema_hash, built_sm, built_os) = unsafe {
        (
            std::ptr::addr_of!((*ptr).schema_hash).read(),
            std::ptr::addr_of!((*ptr).built_sm).read(),
            std::ptr::addr_of!((*ptr).built_os).read(),
        )
    };
    validate_sidecar_schema_hash(schema_hash, path)?;
    let actual_arch =
        validate_sidecar_built_target(built_sm, built_os, expected_arch, cfg!(windows), path)?;
    // SAFETY: `abi_version`, `struct_size`, `schema_hash`, and target `(built_sm, built_os)` all match.
    let table = unsafe { ptr.read() };
    if let Err(missing) = table.validate_required_slots(Some(actual_arch), cfg!(windows)) {
        return Err(Error::Kernel(format!(
            "sidecar {} ({}) is missing required non-null kernel_table slots: {}",
            path.display(),
            actual_arch.as_str(),
            missing.join(", ")
        )));
    }
    Ok((table, actual_arch))
}

/// Parse the expected [`crate::SmArch`] encoded in a canonical Strassen kernel sidecar filename
/// (`libstrassen_kernels_sm89.so`, `strassen_kernels_sm89.dll`,
/// `libstrassen_kernels_sm89-linux-x86_64-<hash>.so`, etc.).
///
/// Used at `dlopen`/`LoadLibrary` and `--check-sidecar-abi` probe time so a dev hot-swap of an
/// `sm86` blob renamed to `libstrassen_kernels_sm89.so` fails closed even when no explicit
/// `--arch` flag was passed (`cl-1446`).
pub fn expected_arch_from_sidecar_filename(path: &Path) -> Option<crate::SmArch> {
    let name = path.file_name()?.to_str()?;
    let rest = name
        .strip_prefix("libstrassen_kernels_sm")
        .or_else(|| name.strip_prefix("strassen_kernels_sm"))?;
    let digit_end = rest
        .bytes()
        .position(|b| !b.is_ascii_digit())
        .unwrap_or(rest.len());
    if digit_end == 0 {
        return None;
    }
    let suffix = &rest[digit_end..];
    if !(suffix.starts_with('.') || suffix.starts_with('-')) {
        return None;
    }
    let sm_code: u32 = rest[..digit_end].parse().ok()?;
    crate::SmArch::from_sm_code(sm_code)
}

/// Verified header metadata returned by [`probe_sidecar_abi`].
#[cfg(feature = "cuda")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SidecarProbeInfo {
    pub abi_version: u32,
    pub schema_hash: u64,
    pub built_sm: crate::SmArch,
    pub sha256: String,
}

#[cfg(feature = "cuda")]
fn dlopen_open_sidecar(file: std::fs::File, path: &Path) -> Result<OpenSidecarLib> {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd as _;
        let fd_path = format!("/proc/self/fd/{}", file.as_raw_fd());
        // SAFETY: Loading the exact open fd whose bytes were just hashed/verified (zero TOCTOU).
        // Keep `file` open inside `OpenSidecarLib` until after `dlclose` so Linux cannot reuse the
        // numeric fd and cause glibc `dlopen("/proc/self/fd/<fd>")` to return a cached handle for
        // a different sidecar file.
        let lib = unsafe { Library::new(&fd_path) }
            .map_err(|e| Error::Kernel(format!("failed to load Strassen kernel sidecar {} (via {fd_path}): {e}", path.display())))?;
        Ok(OpenSidecarLib { lib, _backing_file: Some(file) })
    }
    #[cfg(not(target_os = "linux"))]
    {
        drop(file);
        // SAFETY: Loading a native Strassen kernel sidecar library at `path`.
        let lib = unsafe { Library::new(path) }
            .map_err(|e| Error::Kernel(format!("failed to load Strassen kernel sidecar {}: {e}", path.display())))?;
        Ok(OpenSidecarLib { lib, _backing_file: None })
    }
}

fn open_and_hash_sidecar(path: &Path) -> Result<(std::fs::File, String)> {
    let mut file = std::fs::File::open(path)
        .map_err(|e| Error::Kernel(format!("failed to open Strassen kernel sidecar {}: {e}", path.display())))?;
    let sha256 = crate::pins::sha256_reader(&mut file)
        .map_err(|e| Error::Kernel(format!("failed to hash Strassen kernel sidecar {}: {e}", path.display())))?;
    Ok((file, sha256))
}

/// Dynamically open a Strassen kernel sidecar library at `path` and validate its `kernel_table()`
/// export against [`SIDECAR_ABI_VERSION`], `size_of::<RawKernelTable>()`, [`SIDECAR_SCHEMA_HASH`],
/// compiled `(built_sm, built_os)`, and required non-null slots, returning its actual SHA-256.
#[cfg(feature = "cuda")]
pub fn probe_sidecar_abi(
    path: &Path,
    expected_arch: Option<crate::SmArch>,
) -> Result<SidecarProbeInfo> {
    let (file, sha256) = open_and_hash_sidecar(path)?;
    let open_lib = dlopen_open_sidecar(file, path)?;
    let effective_expected = expected_arch.or_else(|| expected_arch_from_sidecar_filename(path));
    let (table, built_sm) = load_raw_kernel_table(&open_lib.lib, path, effective_expected)?;
    Ok(SidecarProbeInfo { abi_version: table.abi_version, schema_hash: table.schema_hash, built_sm, sha256 })
}

/// Dynamically open a Strassen kernel sidecar library at `path` and validate its `kernel_table()`.
#[cfg(feature = "cuda")]
pub fn probe_sidecar_abi_version(path: &Path) -> Result<u32> {
    probe_sidecar_abi(path, None).map(|info| info.abi_version)
}

/// Inspect an on-disk kernel sidecar file and return its actual SHA-256 digest labeled explicitly
/// as [`SidecarIdentitySource::DiskProbe`] with `schema_hash: None` and `built_sm: None`.
///
/// Never `dlopen`s the library, never populates [`loaded_sidecar_identity`], and never claims a
/// verified loaded ABI schema (use [`KernelSidecarBundle::load_for_arch`] to load a handle for
/// dispatch, or [`probe_sidecar_abi`] for explicit `--check-sidecar-abi` probing).
pub fn probe_sidecar_identity(
    path: &Path,
    _expected_arch: Option<crate::SmArch>,
) -> Result<LoadedSidecarIdentity> {
    let (_file, sha256) = open_and_hash_sidecar(path)?;
    Ok(LoadedSidecarIdentity {
        path: path.to_path_buf(),
        sha256,
        schema_hash: None,
        built_sm: None,
        source: SidecarIdentitySource::DiskProbe,
    })
}

#[cfg(any(feature = "cuda", test))]
fn check_sidecar_digest_value(
    actual_sha: &str,
    path: &Path,
    effective_arch: Option<crate::SmArch>,
    strict_pins: bool,
    allow_unpinned: bool,
    expected_sha_lookup: impl Fn(crate::SmArch) -> Option<&'static str>,
) -> std::result::Result<(), SidecarError> {
    if allow_unpinned {
        return Ok(());
    }
    match effective_arch {
        Some(arch) => match expected_sha_lookup(arch) {
            Some(expected_sha) if !actual_sha.eq_ignore_ascii_case(expected_sha) => {
                Err(SidecarError::DigestMismatch {
                    path: path.to_path_buf(), arch,
                    expected: expected_sha.to_ascii_lowercase(), actual: actual_sha.to_owned(),
                })
            }
            Some(_) => Ok(()),
            None if strict_pins => Err(SidecarError::MissingPin {
                path: path.to_path_buf(), target: crate::pins::CURRENT_TARGET, arch,
            }),
            None => Ok(()),
        },
        None if strict_pins => Err(SidecarError::UnknownArch { path: path.to_path_buf() }),
        None => Ok(()),
    }
}

/// Verify an already-opened sidecar file against its compiled-in SHA-256 pin BEFORE `dlopen`,
/// returning the lowercase 64-hex SHA-256 digest of `file` (`cl-1446`).
#[cfg(any(feature = "cuda", test))]
fn verify_open_sidecar_digest(
    file: &mut std::fs::File,
    path: &Path,
    effective_arch: Option<crate::SmArch>,
    strict_pins: bool,
    allow_unpinned: bool,
    expected_sha_lookup: impl Fn(crate::SmArch) -> Option<&'static str>,
) -> std::result::Result<String, SidecarError> {
    let actual_sha = crate::pins::sha256_reader(file).unwrap_or_default();
    check_sidecar_digest_value(&actual_sha, path, effective_arch, strict_pins, allow_unpinned, expected_sha_lookup)?;
    Ok(actual_sha)
}

#[cfg(feature = "cuda")]
impl KernelSidecarBundle {
    /// Open a precompiled C-ABI kernel sidecar library and load every kernel launcher in a single
    /// `dlsym("kernel_table")` lookup, verifying any SM architecture encoded in `path`'s filename.
    pub fn load(path: &Path) -> Result<Self> {
        Self::load_for_arch(path, expected_arch_from_sidecar_filename(path))
    }

    /// Open a precompiled C-ABI kernel sidecar library and verify its compiled-in SHA-256 pin
    /// (BEFORE `dlopen`, closing TOCTOU via `/proc/self/fd/<fd>` on Linux) and that it was compiled
    /// for `expected_arch` (falling back to any SM encoded in `path`'s filename).
    pub fn load_for_arch(path: &Path, expected_arch: Option<crate::SmArch>) -> Result<Self> {
        Self::load_for_arch_with_policy(
            path,
            expected_arch,
            crate::pins::strict_kernel_pins_enabled(),
            crate::pins::allow_unpinned_kernels_active(),
            crate::pins::expected_sha256_for_arch,
        )
    }

    fn load_for_arch_with_policy(
        path: &Path,
        expected_arch: Option<crate::SmArch>,
        strict_pins: bool,
        allow_unpinned: bool,
        expected_sha_lookup: impl Fn(crate::SmArch) -> Option<&'static str>,
    ) -> Result<Self> {
        let effective_expected =
            expected_arch.or_else(|| expected_arch_from_sidecar_filename(path));
        let mut file = std::fs::File::open(path).map_err(|e| {
            Error::Kernel(format!(
                "failed to open Strassen kernel sidecar {}: {e}",
                path.display()
            ))
        })?;
        let actual_sha = verify_open_sidecar_digest(
            &mut file,
            path,
            effective_expected,
            strict_pins,
            allow_unpinned,
            expected_sha_lookup,
        )?;
        let lib = dlopen_open_sidecar(file, path)?;
        let (table, built_sm) = load_raw_kernel_table(&lib.lib, path, effective_expected)?;
        *LOADED_SIDECAR_IDENTITY
            .write()
            .unwrap_or_else(|e| e.into_inner()) = Some(LoadedSidecarIdentity {
            path: path.to_path_buf(),
            sha256: actual_sha.clone(),
            schema_hash: Some(table.schema_hash),
            built_sm: Some(built_sm),
            source: SidecarIdentitySource::LoadedHandle,
        });
        Ok(Self {
            _lib: lib,
            built_sm,
            sha256: actual_sha,
            schema_hash: table.schema_hash,
            elementwise: StrassenElementwiseBundle::try_from_table(&table),
            cudnn: StrassenCudnnBundle::try_from_table(&table),
            ltx_ops: StrassenLtxOpsBundle::try_from_table(&table),
            conv_vae: StrassenConvVaeBundle::try_from_table(&table),
            vae_3d: StrassenVae3dBundle::try_from_table(&table),
            audio_f32: StrassenAudioF32Bundle::try_from_table(&table),
            ggml: StrassenGgmlBundle::try_from_table(&table),
            attn_sol: StrassenAttnSolBundle::from_table(&table),
            quant: StrassenQuantOpsBundle::from_table(&table),
        })
    }

    /// Compiled SM architecture reported by the loaded sidecar's `kernel_table()`.
    #[inline]
    pub fn built_sm(&self) -> crate::SmArch {
        self.built_sm
    }

    /// Lowercase 64-hex SHA-256 digest of the exact file descriptor loaded into this bundle.
    #[inline]
    pub fn sha256(&self) -> &str {
        &self.sha256
    }

    /// 64-bit ABI schema hash reported by the loaded sidecar's `kernel_table()`.
    #[inline]
    pub fn schema_hash(&self) -> u64 {
        self.schema_hash
    }

    /// Auto-discover and open the OS-appropriate per-SM kernel sidecar library for `arch`.
    pub fn discover_and_load(arch: crate::SmArch) -> Result<Self> {
        let path = crate::discover_sidecar_path(arch).ok_or_else(|| {
            let searched: Vec<String> = crate::sidecar_search_candidates(arch)
                .into_iter()
                .map(|p| p.display().to_string())
                .collect();
            Error::Kernel(format!(
                "could not locate {} (searched: {})",
                arch.sidecar_filename(),
                searched.join(", ")
            ))
        })?;
        Self::load_for_arch(&path, Some(arch))
    }

    #[inline]
    pub fn has_elementwise(&self) -> bool {
        self.elementwise.is_some()
    }

    #[inline]
    pub fn has_cudnn(&self) -> bool {
        self.cudnn.is_some()
    }

    #[inline]
    pub fn has_ltx_ops(&self) -> bool {
        self.ltx_ops.is_some()
    }

    #[inline]
    pub fn has_conv_vae(&self) -> bool {
        self.conv_vae.is_some()
    }

    #[inline]
    pub fn has_int8_convrot(&self) -> bool {
        self.quant.int8_rotate_quantize.is_some() && self.quant.int8_mma_sync_gemm.is_some()
    }

    #[inline]
    pub fn has_fp8_quantize(&self) -> bool {
        self.quant.fp8_quantize.is_some()
    }

    #[inline]
    pub fn has_fp8_gemm(&self) -> bool {
        self.quant.fp8_quantize.is_some() && self.quant.fp8_gemm.is_some()
    }

    #[inline]
    pub fn has_cutlass_fp8_gemm_evt_sm120(&self) -> bool {
        self.quant.cutlass_fp8_gemm_evt_workspace_bytes.is_some()
            && self.quant.cutlass_fp8_gemm_evt_res_gate_sm120.is_some()
    }

    #[inline]
    pub fn has_moe_grouped_gemm_swiglu(&self) -> bool {
        self.elementwise
            .as_ref()
            .is_some_and(|e| e.moe_grouped_gemm_swiglu_bf16.is_some())
    }

    #[inline]
    pub fn has_int8_tma_gemm(&self) -> bool {
        self.quant.int8_rotate_quantize.is_some() && self.quant.int8_tma_gemm.is_some()
    }

    #[inline]
    pub fn has_int8_gemv(&self) -> bool {
        self.quant.int8_gemv.is_some()
    }

    #[inline]
    pub fn has_svdq(&self) -> bool {
        self.quant.svdq_quantize.is_some() && self.quant.svdq_gemm.is_some()
    }

    #[inline]
    pub fn has_w4a8(&self) -> bool {
        self.quant.int8_rotate_quantize.is_some() && self.quant.w4a8_gemm.is_some()
    }

    #[inline]
    pub fn has_w4a8_unpack(&self) -> bool {
        self.quant.w4a8_unpack.is_some()
    }

    #[inline]
    pub fn has_nvfp4(&self) -> bool {
        self.quant.nvfp4_gemm.is_some()
    }

    #[inline]
    pub fn has_nvfp4_sm100(&self) -> bool {
        self.quant.nvfp4_sm100_workspace_bytes.is_some() && self.quant.nvfp4_sm100_gemm.is_some()
    }

    #[inline]
    pub fn has_lora_bake_fp8_rowwise(&self) -> bool {
        self.quant.lora_bake_fp8_rowwise.is_some()
    }

    #[inline]
    pub fn has_lora_bake_int8_convrot(&self) -> bool {
        self.quant.lora_bake_int8_convrot.is_some()
    }

    #[inline]
    pub fn has_lora_bake_nvfp4(&self) -> bool {
        self.quant.lora_bake_nvfp4.is_some()
    }

    #[inline]
    pub fn has_lokr_expand_chunk(&self) -> bool {
        self.quant.lokr_expand_chunk.is_some()
    }

    #[inline]
    pub fn has_conv8(&self) -> bool {
        self.quant.conv8.is_some() && self.quant.conv8_quant.is_some()
    }

    #[inline]
    pub fn has_rotate_prologue(&self) -> bool {
        self.quant.int8_rotate_quantize_prologue.is_some()
    }

    #[inline]
    pub fn has_optional_cozy_extensions(&self) -> (bool, bool, bool) {
        (
            self.has_int8_gemv(),
            self.quant.fp8_quantize.is_some(),
            self.has_svdq(),
        )
    }

    #[inline]
    pub fn has_fused_epilogues(&self) -> bool {
        self.elementwise.as_ref().is_some_and(|e| {
            e.fused_adaln_rmsnorm_bf16.is_some()
                && e.fused_adaln_layernorm_bf16.is_some()
                && e.fused_gate_residual_bf16.is_some()
                && e.fused_qk_rmsnorm_rope_bf16.is_some()
                && e.fused_rmsnorm_rope_split_per_head_bf16.is_some()
        })
    }

    #[inline]
    pub fn has_fused_tanh_gate_residual(&self) -> bool {
        self.elementwise
            .as_ref()
            .is_some_and(|e| e.fused_tanh_gate_residual_bf16.is_some())
    }

    #[inline]
    pub fn has_fused_blocks(&self) -> bool {
        self.elementwise.as_ref().is_some_and(|e| {
            e.fused_blocks_workspace_bytes.is_some()
                && e.fused_qkv_norm_rope_bf16.is_some()
                && e.fused_qkv_norm_rope_quant_int8.is_some()
                && e.fused_residual_rmsnorm_adaln_bf16.is_some()
                && e.fused_residual_rmsnorm_adaln_fp8.is_some()
        })
    }

    #[inline]
    pub fn has_fused_residual_rmsnorm_adaln_int8(&self) -> bool {
        self.elementwise
            .as_ref()
            .is_some_and(|e| e.fused_residual_rmsnorm_adaln_int8.is_some())
    }

    #[inline]
    pub fn has_fused_rmsnorm_adaln_int8(&self) -> bool {
        self.elementwise
            .as_ref()
            .is_some_and(|e| e.fused_rmsnorm_adaln_int8.is_some())
    }

    #[inline]
    pub fn has_tile_blend_linear_bf16(&self) -> bool {
        self.vae_3d
            .as_ref()
            .is_some_and(|v| v.tile_blend_linear_bf16.is_some())
    }

    #[inline]
    pub fn has_flash_sdpa_bf16_fp16acc(&self) -> bool {
        self.elementwise
            .as_ref()
            .is_some_and(|e| e.flash_sdpa_bf16_fp16acc.is_some())
    }

    #[inline]
    pub fn has_flash_sdpa_d128_causal(&self) -> bool {
        self.elementwise
            .as_ref()
            .is_some_and(|e| e.flash_sdpa_d128_causal.is_some())
    }

    #[inline]
    pub fn has_vae_3d(&self) -> bool {
        self.vae_3d.is_some()
    }

    #[inline]
    pub fn has_audio_f32(&self) -> bool {
        self.audio_f32.is_some()
    }

    #[inline]
    pub fn has_ggml(&self) -> bool {
        self.ggml.is_some()
    }

    #[inline]
    pub fn has_cast_dtype(&self) -> bool {
        self.vae_3d.as_ref().is_some_and(|v| v.cast_dtype.is_some())
    }

    #[inline]
    pub fn has_copy_strided(&self) -> bool {
        self.vae_3d
            .as_ref()
            .is_some_and(|v| v.copy_strided.is_some())
    }

    #[inline]
    pub fn has_conv3d_dense(&self) -> bool {
        self.vae_3d
            .as_ref()
            .is_some_and(|v| v.conv3d_f32.is_some() && v.conv3d_bf16.is_some())
    }

    #[inline]
    pub fn has_audio_f32_ew(&self) -> bool {
        self.audio_f32.as_ref().is_some_and(|a| {
            a.add_f32_inplace.is_some()
                && a.scale_f32_inplace.is_some()
                && a.clamp_f32_inplace.is_some()
                && a.silu_f32.is_some()
                && a.pad_1d_replicate.is_some()
                && a.kaiser_sinc_resample1d_f32.is_some()
        })
    }

    #[inline]
    pub fn has_zero_center_rms_norm(&self) -> bool {
        self.elementwise
            .as_ref()
            .is_some_and(|e| e.zero_center_rms_norm_bf16.is_some())
            && self
                .vae_3d
                .as_ref()
                .is_some_and(|v| v.zero_center_rms_norm_f32.is_some())
    }

    #[inline]
    pub fn has_situ_ops(&self) -> bool {
        self.elementwise.as_ref().is_some_and(|e| {
            e.clamp_bf16_inplace.is_some()
                && e.situ_bf16.is_some()
                && e.sigmoid_mul_bf16.is_some()
        })
    }

    #[inline]
    pub fn has_cudnn_conv2d_nhwc(&self) -> bool {
        self.cudnn
            .as_ref()
            .is_some_and(|c| c.conv2d_nhwc_bf16.is_some() && c.conv2d_prepare.is_some())
    }

    #[inline]
    pub fn has_cudnn_conv2d_nhwc_f16(&self) -> bool {
        self.cudnn
            .as_ref()
            .is_some_and(|c| c.conv2d_nhwc_f16.is_some())
    }

    #[inline]
    pub fn has_cudnn_conv3d(&self) -> bool {
        self.cudnn.as_ref().is_some_and(|c| {
            c.conv3d_workspace_bytes.is_some()
                && c.conv3d_ndhwc_bf16.is_some()
                && c.conv3d_ndhwc_f32.is_some()
                && c.conv3d_bf16_ex.is_some()
                && c.conv3d_f32_ex.is_some()
        })
    }

    #[inline]
    pub fn has_cudnn_conv3d_f16(&self) -> bool {
        self.cudnn.as_ref().is_some_and(|c| {
            c.conv3d_workspace_bytes.is_some()
                && c.conv3d_ndhwc_f16.is_some()
                && c.conv3d_f16_ex.is_some()
        })
    }

    #[inline]
    pub fn has_cudnn_sdpa_causal(&self) -> bool {
        self.cudnn
            .as_ref()
            .is_some_and(|c| c.sdpa_causal_bf16.is_some())
    }

    #[inline]
    pub fn has_row_softmax_bf16(&self) -> bool {
        self.elementwise
            .as_ref()
            .is_some_and(|e| e.row_softmax_bf16.is_some())
    }

    #[inline]
    pub fn has_row_softmax_f16(&self) -> bool {
        self.elementwise
            .as_ref()
            .is_some_and(|e| e.row_softmax_f16.is_some())
    }

    #[inline]
    pub fn has_moe_ops(&self) -> bool {
        self.elementwise
            .as_ref()
            .is_some_and(|e| e.gather_rows_bf16.is_some() && e.moe_combine_bf16.is_some())
    }

    #[inline]
    pub fn has_attn_fwd(&self) -> bool {
        self.attn_sol.attn_workspace_bytes.is_some() && self.attn_sol.attn_fwd.is_some()
    }

    #[inline]
    pub fn has_sol_attn(&self) -> bool {
        self.has_attn_fwd()
            || (self.attn_sol.workspace_bytes.is_some() && self.attn_sol.sol_bf16.is_some())
    }

    #[inline]
    pub fn has_int8_attn(&self) -> bool {
        self.built_sm != crate::SmArch::Sm103
            && (self.has_attn_fwd()
                || (self.attn_sol.workspace_bytes.is_some()
                    && self.attn_sol.int8_dense_bf16.is_some()))
    }

    #[inline]
    pub fn has_ck_sage_int8_attn(&self) -> bool {
        self.attn_sol.ck_sage_workspace_bytes.is_some()
            && self.attn_sol.ck_sage_int8_bf16.is_some()
    }

    #[inline]
    pub fn has_ck_sol_int8_attn(&self) -> bool {
        self.attn_sol.ck_sol_workspace_bytes.is_some()
            && self.attn_sol.ck_sol_int8_bf16.is_some()
    }

    #[inline]
    pub fn attn_sol(&self) -> &StrassenAttnSolBundle {
        &self.attn_sol
    }

    pub fn require_elementwise(&self) -> Result<&StrassenElementwiseBundle> {
        self.elementwise.as_ref().ok_or_else(|| {
            Error::Kernel(
                "loaded sidecar library is missing required elementwise symbols; rebuild sidecar"
                    .into(),
            )
        })
    }

    pub fn require_vae_3d(&self) -> Result<&StrassenVae3dBundle> {
        self.vae_3d.as_ref().ok_or_else(|| {
            Error::Kernel(
                "loaded sidecar library is missing vae_3d symbols; rebuild sidecar".into(),
            )
        })
    }

    #[inline]
    pub fn audio_f32(&self) -> Option<&StrassenAudioF32Bundle> {
        self.audio_f32.as_ref()
    }

    pub fn require_audio_f32(&self) -> Result<&StrassenAudioF32Bundle> {
        self.audio_f32.as_ref().ok_or_else(|| {
            Error::Kernel(
                "loaded sidecar library is missing audio_f32 symbols; rebuild sidecar".into(),
            )
        })
    }

    #[inline]
    pub fn cudnn(&self) -> Option<&StrassenCudnnBundle> {
        self.cudnn.as_ref()
    }

    pub fn require_ltx_ops(&self) -> Result<&StrassenLtxOpsBundle> {
        self.ltx_ops.as_ref().ok_or_else(|| {
            Error::Kernel(
                "loaded sidecar library is missing LTX-2.5 symbols; rebuild sidecar".into(),
            )
        })
    }

    pub fn require_conv_vae(&self) -> Result<&StrassenConvVaeBundle> {
        self.conv_vae.as_ref().ok_or_else(|| {
            Error::Kernel(
                "loaded sidecar library is missing required conv_vae symbols; rebuild sidecar"
                    .into(),
            )
        })
    }

    #[inline]
    pub fn quant(&self) -> &StrassenQuantOpsBundle {
        &self.quant
    }

    #[inline]
    pub fn ggml(&self) -> Option<&StrassenGgmlBundle> {
        self.ggml.as_ref()
    }

    pub fn require_ggml(&self) -> Result<&StrassenGgmlBundle> {
        self.ggml.as_ref().ok_or_else(|| {
            Error::Kernel(
                "loaded sidecar library is missing required ggml-cuda LLM symbols; rebuild sidecar"
                    .into(),
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    #[cfg(all(feature = "cuda", target_os = "linux"))]
    static LOADED_IDENTITY_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[cfg(all(feature = "cuda", target_os = "linux"))]
    fn compile_mock_sidecar_so(
        dir: &Path,
        stem: &str,
        filename: &str,
        built_sm: u32,
        schema_hash: u64,
        populate_slots: bool,
    ) -> PathBuf {
        let src = dir.join(format!("{stem}.c"));
        let out = dir.join(filename);
        let slot_count = KERNEL_TABLE_SLOT_COUNT;
        let struct_size = size_of::<RawKernelTable>();
        let fill = if populate_slots {
            format!(
                "for (unsigned i = 0; i < {slot_count}u; ++i) kTable.slots[i] = (void*)&dummy_fn;"
            )
        } else {
            String::new()
        };
        let code = format!(
            "#include <stdint.h>\n\
static int dummy_fn(void) {{ return 0; }}\n\
typedef struct {{ uint32_t abi_version; uint32_t struct_size; uint64_t schema_hash; uint32_t built_sm; uint32_t built_os; void* slots[{slot_count}]; }} FakeKernelTable;\n\
static FakeKernelTable kTable;\n\
__attribute__((constructor)) static void init_table(void) {{\n\
    kTable.abi_version = {abi}u; kTable.struct_size = {struct_size}u;\n\
    kTable.schema_hash = 0x{schema_hash:016x}ULL; kTable.built_sm = {built_sm}u; kTable.built_os = {os_code}u;\n\
    {fill}\n\
}}\n\
const FakeKernelTable* kernel_table(void) {{ return &kTable; }}\n",
            abi = SIDECAR_ABI_VERSION,
            os_code = SIDECAR_TARGET_OS_LINUX,
        );
        std::fs::write(&src, code).expect("write mock sidecar C source");
        let status = std::process::Command::new("cc")
            .args(["-shared", "-fPIC", "-o"])
            .arg(&out)
            .arg(&src)
            .status()
            .expect("invoke C compiler for mock sidecar test");
        assert!(status.success(), "cc failed compiling mock sidecar {stem}");
        out
    }

    #[test]
    fn generated_kernel_table_and_abi_structs_match_v3_layout() {
        assert_eq!(SIDECAR_ABI_VERSION, 3);
        assert_ne!(SIDECAR_SCHEMA_HASH, 0);
        assert_eq!(KERNEL_TABLE_SLOT_COUNT, 254);
        assert_eq!(
            size_of::<RawKernelTable>(),
            24 + KERNEL_TABLE_SLOT_COUNT * size_of::<usize>(),
            "RawKernelTable size must match C++20 KernelTable (24-byte header + N pointers)"
        );
        let empty = RawKernelTable::empty();
        assert_eq!(empty.abi_version, SIDECAR_ABI_VERSION);
        assert_eq!(empty.struct_size as usize, size_of::<RawKernelTable>());
        assert_eq!(empty.schema_hash, SIDECAR_SCHEMA_HASH);
        assert_eq!(empty.built_sm, 0);
        assert_eq!(empty.built_os, 0);

        #[cfg(target_pointer_width = "64")]
        {
            assert_eq!(size_of::<CozyInt8Prologue>(), 56);
            assert_eq!(size_of::<StrassenLoraBakeDelta>(), 112);
            assert_eq!(size_of::<StrassenAttnDesc>(), 136);
            assert_eq!(size_of::<StrassenCudnnSdpaDesc>(), 120);
        }

        // Shared generated head_dim capability predicates from kernels.toml
        assert!(attention_forward_supports_head_dim(64));
        assert!(attention_forward_supports_head_dim(128));
        assert!(attention_forward_supports_head_dim(256));
        assert!(!attention_forward_supports_head_dim(96));
        assert!(ck_attention_int8_mma_supports_head_dim(64));
        assert!(ck_attention_int8_mma_supports_head_dim(128));
        assert!(ck_attention_int8_mma_supports_head_dim(256));
        assert!(!ck_attention_int8_mma_supports_head_dim(80));
        assert!(ck_block_sparse_attention_int8_mma_supports_head_dim(128));
        assert!(!ck_block_sparse_attention_int8_mma_supports_head_dim(64));
        assert!(ck_block_sparse_attention_workspace_bytes_supports_head_dim(128));
        assert!(neighborhood_attention_3d_supports_head_dim(16));
        assert!(neighborhood_attention_3d_supports_head_dim(128));
        assert!(!neighborhood_attention_3d_supports_head_dim(256));

        let default_prologue = CozyInt8Prologue::default();
        assert_eq!(default_prologue.norm, CozyInt8Prologue::NORM_NONE);
        assert_eq!(default_prologue.activation, CozyInt8Prologue::ACT_NONE);
        assert_eq!(default_prologue.rows_per_entry, 1);
        assert!(default_prologue.scale.is_null());
        assert!(default_prologue.shift.is_null());
        assert!(default_prologue.up.is_null());

        let default_sdpa = StrassenCudnnSdpaDesc::default();
        assert_eq!(default_sdpa.dtype, StrassenCudnnSdpaDesc::DTYPE_BF16);
        assert_eq!(default_sdpa.q_batch_stride, -1);
    }

    #[test]
    fn sidecar_abi_version_schema_hash_built_sm_and_slots_fail_closed() {
        let p = Path::new("/tmp/libstrassen_kernels_sm120.so");
        validate_sidecar_abi_version(Some(SIDECAR_ABI_VERSION), p).unwrap();
        let missing = validate_sidecar_abi_version(None, p).unwrap_err();
        assert!(missing.to_string().contains("kernel_table"));
        let bad_ver = validate_sidecar_abi_version(Some(SIDECAR_ABI_VERSION + 1), p).unwrap_err();
        assert!(bad_ver.to_string().contains("sidecar ABI mismatch"));

        validate_sidecar_schema_hash(SIDECAR_SCHEMA_HASH, p).unwrap();
        let bad_hash = validate_sidecar_schema_hash(SIDECAR_SCHEMA_HASH ^ 1, p).unwrap_err();
        assert!(bad_hash.to_string().contains("schema_hash mismatch"));

        assert_eq!(
            validate_sidecar_built_target(120, SIDECAR_TARGET_OS_LINUX, Some(crate::SmArch::Sm120), false, p).unwrap(),
            crate::SmArch::Sm120
        );
        let sm_mismatch =
            validate_sidecar_built_target(89, SIDECAR_TARGET_OS_LINUX, Some(crate::SmArch::Sm120), false, p).unwrap_err();
        assert!(sm_mismatch.to_string().contains("SM architecture mismatch"));
        let bad_sm = validate_sidecar_built_target(75, SIDECAR_TARGET_OS_LINUX, None, false, p).unwrap_err();
        assert!(bad_sm.to_string().contains("unsupported compiled SM"));
        let bad_os = validate_sidecar_built_target(120, SIDECAR_TARGET_OS_WINDOWS, None, false, p).unwrap_err();
        assert!(bad_os.to_string().contains("target OS mismatch"));

        let empty = RawKernelTable::empty();
        let missing_slots = empty
            .validate_required_slots(Some(crate::SmArch::Sm120), false)
            .unwrap_err();
        assert!(missing_slots.contains(&"rms_norm_bf16"));
        assert!(missing_slots.contains(&"cudnn_sdpa_prepare_desc"));
        assert!(missing_slots.contains(&"gemm_fp8_tma"));
        assert!(missing_slots.contains(&"strassen_argmax_f32"));
        assert!(missing_slots.contains(&"strassen_gdn_decay_gate"));
        assert!(missing_slots.contains(&"strassen_ggml_add_rms_norm_q8_1"));
        assert!(missing_slots.contains(&"strassen_ggml_kv_scatter"));
        assert!(missing_slots.contains(&"strassen_ggml_qsa_sparse_mask"));
        assert!(missing_slots.contains(&"strassen_ggml_rms_norm_q8_1"));
        assert!(missing_slots.contains(&"strassen_moe_weighted_sum_f32"));
        assert!(missing_slots.contains(&"strassen_ple_gather_conv_f32"));
        assert!(missing_slots.contains(&"residual_rms_norm_adaln_quantize_int8"));
        assert!(missing_slots.contains(&"rms_norm_adaln_quantize_int8"));
        assert!(missing_slots.contains(&"tile_blend_linear_bf16"));
        assert!(missing_slots.contains(&"ck_block_sparse_attention_int8_mma"));
        assert!(missing_slots.contains(&"ck_block_sparse_attention_workspace_bytes"));

        let missing_sm103 = empty
            .validate_required_slots(Some(crate::SmArch::Sm103), false)
            .unwrap_err();
        assert!(missing_sm103.contains(&"residual_rms_norm_adaln_quantize_int8"));
        assert!(missing_sm103.contains(&"rms_norm_adaln_quantize_int8"));
        assert!(missing_sm103.contains(&"tile_blend_linear_bf16"));
        assert!(!missing_sm103.contains(&"ck_block_sparse_attention_int8_mma"));
        assert!(!missing_sm103.contains(&"ck_block_sparse_attention_workspace_bytes"));

        assert_eq!(
            expected_arch_from_sidecar_filename(Path::new("/opt/libstrassen_kernels_sm89.so")),
            Some(crate::SmArch::Sm89)
        );
        assert_eq!(
            expected_arch_from_sidecar_filename(Path::new(
                "/tmp/libstrassen_kernels_sm120-linux-x86_64-0123456789ab.so"
            )),
            Some(crate::SmArch::Sm120)
        );
        assert_eq!(
            expected_arch_from_sidecar_filename(Path::new("strassen_kernels_sm86.dll")),
            Some(crate::SmArch::Sm86)
        );
        assert_eq!(
            expected_arch_from_sidecar_filename(Path::new("strassen_kernels_sm75.dll")),
            None
        );
        assert_eq!(
            expected_arch_from_sidecar_filename(Path::new("libvarena.so")),
            None
        );
    }

    #[cfg(all(feature = "cuda", target_os = "linux"))]
    #[test]
    fn dlopen_rejects_wrong_built_sm_even_when_renamed_to_matching_filename() {
        let _guard = LOADED_IDENTITY_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let dir = tempfile::tempdir().expect("create tempdir");
        let build_fake_sidecar = |built_sm: u32, filename: &str| -> std::path::PathBuf {
            compile_mock_sidecar_so(
                dir.path(),
                &format!("fake_sm{built_sm}"),
                filename,
                built_sm,
                SIDECAR_SCHEMA_HASH,
                true,
            )
        };

        // 1. An sm86 sidecar renamed to `libstrassen_kernels_sm89.so` MUST fail loudly on
        //    both `--check-sidecar-abi` (`probe_sidecar_abi_version`) and `KernelSidecarBundle::load`!
        let renamed_sm86 = build_fake_sidecar(86, "libstrassen_kernels_sm89.so");
        let err = probe_sidecar_abi_version(&renamed_sm86).unwrap_err();
        assert!(
            err.to_string().contains("SM architecture mismatch"),
            "unexpected probe error: {err}"
        );
        let err = match KernelSidecarBundle::load(&renamed_sm86) {
            Ok(_) => panic!("renamed sm86 sidecar must be rejected by KernelSidecarBundle::load"),
            Err(e) => e,
        };
        assert!(
            err.to_string().contains("SM architecture mismatch"),
            "unexpected load error: {err}"
        );

        // 2. A genuinely built sm89 sidecar passes for sm89, and fails loudly if loaded for sm120.
        let genuine_sm89 = build_fake_sidecar(89, "libstrassen_kernels_sm89.so");
        let probed = probe_sidecar_abi(&genuine_sm89, None).expect("genuine sm89 probe must pass");
        let genuine_sha = crate::pins::sha256_file(&genuine_sm89).expect("hash genuine sm89");
        assert_eq!(probed.built_sm, crate::SmArch::Sm89);
        assert_eq!(probed.abi_version, SIDECAR_ABI_VERSION);
        assert_eq!(probed.schema_hash, SIDECAR_SCHEMA_HASH);
        assert_eq!(probed.sha256, genuine_sha);

        let bundle = KernelSidecarBundle::load_for_arch(&genuine_sm89, Some(crate::SmArch::Sm89))
            .expect("genuine sm89 load_for_arch(Sm89) must pass");
        assert_eq!(bundle.built_sm(), crate::SmArch::Sm89);
        assert_eq!(bundle.sha256(), genuine_sha);
        assert_eq!(bundle.schema_hash(), SIDECAR_SCHEMA_HASH);
        let recorded = loaded_sidecar_identity().expect("loaded_sidecar_identity must be recorded");
        assert!(recorded.is_loaded_handle());
        assert_eq!(recorded.source, SidecarIdentitySource::LoadedHandle);
        assert_eq!(recorded.sha256, genuine_sha);
        assert_eq!(recorded.schema_hash, Some(SIDECAR_SCHEMA_HASH));
        assert_eq!(recorded.built_sm, Some(crate::SmArch::Sm89));
        drop(bundle);

        let wrong_gpu_err =
            match KernelSidecarBundle::load_for_arch(&genuine_sm89, Some(crate::SmArch::Sm120)) {
                Ok(_) => panic!("sm89 sidecar must fail loudly when loaded for sm120 GPU"),
                Err(e) => e,
            };
        assert!(
            wrong_gpu_err
                .to_string()
                .contains("SM architecture mismatch"),
            "unexpected wrong-GPU error: {wrong_gpu_err}"
        );
    }

    #[cfg(all(feature = "cuda", unix))]
    #[test]
    fn optional_symbol_resolution_handles_non_sidecar_library_gracefully() {
        let this_lib: Library = libloading::os::unix::Library::this().into();
        assert!(load_raw_kernel_table(&this_lib, Path::new("<self>"), None).is_err());

        let empty = RawKernelTable::empty();
        assert!(StrassenElementwiseBundle::try_from_table(&empty).is_none());
        assert!(StrassenCudnnBundle::try_from_table(&empty).is_none());
        assert!(StrassenLtxOpsBundle::try_from_table(&empty).is_none());
        assert!(StrassenConvVaeBundle::try_from_table(&empty).is_none());
        assert!(StrassenVae3dBundle::try_from_table(&empty).is_none());
        assert!(StrassenAudioF32Bundle::try_from_table(&empty).is_none());
        assert!(StrassenGgmlBundle::try_from_table(&empty).is_none());

        let attn_sol = StrassenAttnSolBundle::from_table(&empty);
        let quant = StrassenQuantOpsBundle::from_table(&empty);
        let bundle = KernelSidecarBundle {
            _lib: OpenSidecarLib { lib: this_lib, _backing_file: None },
            built_sm: crate::SmArch::Sm120,
            sha256: String::new(),
            schema_hash: empty.schema_hash,
            elementwise: None,
            cudnn: None,
            ltx_ops: None,
            conv_vae: None,
            vae_3d: None,
            audio_f32: None,
            ggml: None,
            attn_sol,
            quant,
        };
        assert!(!bundle.has_elementwise());
        assert!(!bundle.has_ggml());
        assert!(!bundle.has_attn_fwd());
        assert!(!bundle.has_int8_convrot());
        assert!(!bundle.has_fp8_gemm());
        assert!(!bundle.has_svdq());
        assert!(!bundle.has_nvfp4());
        assert_eq!(bundle.has_optional_cozy_extensions(), (false, false, false));
    }

    #[test]
    fn strict_digest_verification_rejects_tampered_missing_pin_and_unknown_arch() {
        let dir = tempfile::tempdir().expect("create tempdir");
        let blob = dir.path().join("libstrassen_kernels_sm120.so");
        std::fs::write(&blob, b"authentic-sidecar-bytes").expect("write blob");
        let authentic_sha = crate::pins::sha256_file(&blob).expect("hash blob");
        let authentic_static: &'static str = Box::leak(authentic_sha.clone().into_boxed_str());
        let wrong_sha = "0000000000000000000000000000000000000000000000000000000000000000";

        // 1. Exact SHA-256 matches under strict mode.
        let mut f = std::fs::File::open(&blob).unwrap();
        verify_open_sidecar_digest(
            &mut f,
            &blob,
            Some(crate::SmArch::Sm120),
            true,
            false,
            |_| Some(authentic_static),
        )
        .expect("matching sha256 must pass");

        // 2. Tampered file fails closed with SidecarError::DigestMismatch.
        let mut f = std::fs::File::open(&blob).unwrap();
        let err = verify_open_sidecar_digest(
            &mut f,
            &blob,
            Some(crate::SmArch::Sm120),
            true,
            false,
            |_| Some(wrong_sha),
        )
        .unwrap_err();
        assert_eq!(
            err,
            SidecarError::DigestMismatch {
                path: blob.clone(),
                arch: crate::SmArch::Sm120,
                expected: wrong_sha.to_owned(),
                actual: authentic_sha.clone(),
            }
        );
        assert!(err.to_string().contains("sidecar SHA-256 digest mismatch"));

        // 3. Strict mode with missing pin fails closed with SidecarError::MissingPin.
        let mut f = std::fs::File::open(&blob).unwrap();
        let err = verify_open_sidecar_digest(
            &mut f,
            &blob,
            Some(crate::SmArch::Sm120),
            true,
            false,
            |_| None,
        )
        .unwrap_err();
        assert!(matches!(err, SidecarError::MissingPin { .. }));

        // 4. Strict mode with unknown arch fails closed with SidecarError::UnknownArch.
        let mut f = std::fs::File::open(&blob).unwrap();
        let err = verify_open_sidecar_digest(&mut f, &blob, None, true, false, |_| None)
            .unwrap_err();
        assert!(matches!(err, SidecarError::UnknownArch { .. }));

        // 5. Explicit dev-only allow_unpinned bypasses SHA-256 pin refusal and still returns real digest.
        let mut f = std::fs::File::open(&blob).unwrap();
        let unpinned_sha = verify_open_sidecar_digest(
            &mut f,
            &blob,
            Some(crate::SmArch::Sm120),
            true,
            true,
            |_| Some(wrong_sha),
        )
        .expect("allow_unpinned=true bypasses digest check");
        assert_eq!(unpinned_sha, authentic_sha);
    }

    #[test]
    fn probe_sidecar_identity_tracks_on_disk_byte_modifications() {
        let dir = tempfile::tempdir().expect("create tempdir");
        let blob = dir.path().join("libstrassen_kernels_sm120.so");
        std::fs::write(&blob, b"authentic-kernel-v1").expect("write v1");
        let sha_v1 = crate::pins::sha256_file(&blob).expect("hash v1");
        let id_v1 = probe_sidecar_identity(&blob, Some(crate::SmArch::Sm120)).expect("probe v1");
        assert_eq!((id_v1.sha256.as_str(), id_v1.schema_hash, id_v1.built_sm), (sha_v1.as_str(), None, None));
        assert_eq!(id_v1.source, SidecarIdentitySource::DiskProbe);
        assert!(!id_v1.is_loaded_handle());

        std::fs::write(&blob, b"tampered-or-stale-kernel-v2").expect("write v2");
        let sha_v2 = crate::pins::sha256_file(&blob).expect("hash v2");
        assert_ne!(sha_v1, sha_v2);
        let id_v2 = probe_sidecar_identity(&blob, Some(crate::SmArch::Sm120)).expect("probe v2");
        assert_eq!((id_v2.sha256.as_str(), id_v2.schema_hash, id_v2.built_sm), (sha_v2.as_str(), None, None));
        assert_eq!(id_v2.source, SidecarIdentitySource::DiskProbe);
        assert!(!id_v2.is_loaded_handle());
    }

    #[cfg(all(feature = "cuda", target_os = "linux"))]
    #[test]
    fn load_failure_leaves_loaded_sidecar_identity_unpopulated_without_fake_schema() {
        let _guard = LOADED_IDENTITY_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *LOADED_SIDECAR_IDENTITY
            .write()
            .unwrap_or_else(|e| e.into_inner()) = None;

        let dir = tempfile::tempdir().expect("create tempdir");

        // 1. Bad schema hash, missing required slots, and corrupt ELF all fail load AND leave
        //    `loaded_sidecar_identity()` strictly `None` (never recording a disk digest or fake schema).
        let bad_schema = compile_mock_sidecar_so(dir.path(), "bad_schema", "bad_schema_sm89.so", 89, SIDECAR_SCHEMA_HASH ^ 1, true);
        assert!(KernelSidecarBundle::load_for_arch(&bad_schema, Some(crate::SmArch::Sm89)).is_err());
        assert_eq!(loaded_sidecar_identity(), None);

        let missing_slots = compile_mock_sidecar_so(dir.path(), "missing_slots", "missing_slots_sm89.so", 89, SIDECAR_SCHEMA_HASH, false);
        assert!(KernelSidecarBundle::load_for_arch(&missing_slots, Some(crate::SmArch::Sm89)).is_err());
        assert_eq!(loaded_sidecar_identity(), None);

        let corrupt = dir.path().join("libstrassen_kernels_sm89.so");
        std::fs::write(&corrupt, b"not-an-elf-sidecar").expect("write corrupt sidecar");
        assert!(KernelSidecarBundle::load_for_arch(&corrupt, Some(crate::SmArch::Sm89)).is_err());
        assert_eq!(loaded_sidecar_identity(), None);

        // 2. Disk-only `probe_sidecar_identity` reports `DiskProbe` with `schema_hash == None`
        //    and NEVER populates `loaded_sidecar_identity()`.
        let probed = probe_sidecar_identity(&bad_schema, Some(crate::SmArch::Sm89)).expect("disk probe");
        assert_eq!((probed.source, probed.schema_hash, probed.built_sm), (SidecarIdentitySource::DiskProbe, None, None));
        assert!(!probed.is_loaded_handle());
        assert_eq!(loaded_sidecar_identity(), None);

        // 3. Valid sidecar populates `LoadedHandle` with verified schema & SM; a subsequent failed
        //    load NEVER overwrites it with the failed file's digest.
        let valid = compile_mock_sidecar_so(dir.path(), "valid_sm89", "valid_sm89.so", 89, SIDECAR_SCHEMA_HASH, true);
        let valid_sha = crate::pins::sha256_file(&valid).expect("hash valid");
        let _bundle = KernelSidecarBundle::load_for_arch(&valid, Some(crate::SmArch::Sm89))
            .expect("valid sidecar must load");
        let loaded = loaded_sidecar_identity().expect("loaded identity must be recorded");
        assert!(loaded.is_loaded_handle());
        assert_eq!(
            (loaded.source, loaded.sha256.as_str(), loaded.schema_hash, loaded.built_sm),
            (SidecarIdentitySource::LoadedHandle, valid_sha.as_str(), Some(SIDECAR_SCHEMA_HASH), Some(crate::SmArch::Sm89))
        );

        assert!(KernelSidecarBundle::load_for_arch(&bad_schema, Some(crate::SmArch::Sm89)).is_err());
        assert_eq!(
            loaded_sidecar_identity().as_ref().map(|id| id.sha256.as_str()),
            Some(valid_sha.as_str()),
            "failed load must not overwrite existing verified loaded_sidecar_identity"
        );
    }

    #[cfg(all(feature = "cuda", target_os = "linux"))]
    #[test]
    fn dlopen_refuses_tampered_sidecar_before_constructor_executes() {
        let _guard = LOADED_IDENTITY_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let dir = tempfile::tempdir().expect("create tempdir");
        let canary = dir.path().join("constructor_ran.canary");
        let src = dir.path().join("canary_sm89.c");
        let so_path = dir.path().join("libstrassen_kernels_sm89.so");
        let slot_count = KERNEL_TABLE_SLOT_COUNT;
        let struct_size = size_of::<RawKernelTable>();
        let canary_c = canary.to_str().expect("utf-8 canary path");
        let code = format!(
            r#"
#include <stdint.h>
#include <stdio.h>
static int dummy_fn(void) {{ return 0; }}
typedef struct {{
    uint32_t abi_version;
    uint32_t struct_size;
    uint64_t schema_hash;
    uint32_t built_sm;
    uint32_t built_os;
    void* slots[{slot_count}];
}} FakeKernelTable;

static FakeKernelTable kTable;
__attribute__((constructor)) static void init_table(void) {{
    FILE* f = fopen("{canary_c}", "w");
    if (f) {{ fputs("dlopen-ran", f); fclose(f); }}
    kTable.abi_version = {abi}u;
    kTable.struct_size = {struct_size}u;
    kTable.schema_hash = 0x{hash:016x}ULL;
    kTable.built_sm = 89u;
    kTable.built_os = {os_code}u;
    for (unsigned i = 0; i < {slot_count}u; ++i) {{
        kTable.slots[i] = (void*)&dummy_fn;
    }}
}}
const FakeKernelTable* kernel_table(void) {{ return &kTable; }}
"#,
            abi = SIDECAR_ABI_VERSION,
            hash = SIDECAR_SCHEMA_HASH,
            os_code = SIDECAR_TARGET_OS_LINUX,
        );
        std::fs::write(&src, code).expect("write canary sidecar source");
        let status = std::process::Command::new("cc")
            .args(["-shared", "-fPIC", "-o"])
            .arg(&so_path)
            .arg(&src)
            .status()
            .expect("compile canary sidecar");
        assert!(status.success(), "cc failed compiling canary sidecar");

        let real_sha = crate::pins::sha256_file(&so_path).expect("hash compiled .so");
        let real_sha_static: &'static str = Box::leak(real_sha.into_boxed_str());
        let wrong_sha = "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff";

        // 1. Tampered/mismatched SHA-256 MUST fail BEFORE dlopen — constructor canary must NOT exist!
        let err = match KernelSidecarBundle::load_for_arch_with_policy(
            &so_path,
            Some(crate::SmArch::Sm89),
            true,
            false,
            |_| Some(wrong_sha),
        ) {
            Ok(_) => panic!("tampered sidecar must be rejected before dlopen"),
            Err(e) => e,
        };
        assert!(
            err.to_string().contains("sidecar SHA-256 digest mismatch"),
            "unexpected digest error: {err}"
        );
        assert!(
            !canary.exists(),
            "shared library constructor MUST NOT execute when SHA-256 digest verification fails"
        );

        // 2. Exact SHA-256 match loads cleanly via /proc/self/fd/<fd> and executes constructor.
        let bundle = KernelSidecarBundle::load_for_arch_with_policy(
            &so_path,
            Some(crate::SmArch::Sm89),
            true,
            false,
            |_| Some(real_sha_static),
        )
        .expect("matching SHA-256 must load cleanly via /proc/self/fd");
        assert_eq!(bundle.built_sm(), crate::SmArch::Sm89);
        assert!(
            canary.exists(),
            "constructor must execute after SHA-256 verification succeeds"
        );
    }

    #[test]
    fn llama_cpp_upstream_pin_matches_crates_llm_llama_pin() {
        let mut in_llama = false;
        let mut upstream_commit = None::<String>;
        let mut upstream_tag = None::<String>;
        for raw_line in crate::UPSTREAM_PINS_TOML.lines() {
            let line = raw_line.trim();
            if line.starts_with('[') {
                in_llama = line == "[pins.llama_cpp]";
                continue;
            }
            if !in_llama {
                continue;
            }
            if let Some(rest) = line.strip_prefix("commit")
                && let Some((_, rhs)) = rest.split_once('=')
            {
                upstream_commit = Some(rhs.trim().trim_matches('"').to_ascii_lowercase());
            } else if let Some(rest) = line.strip_prefix("tag")
                && let Some((_, rhs)) = rest.split_once('=')
            {
                upstream_tag = Some(rhs.trim().trim_matches('"').to_owned());
            }
        }
        let upstream_commit = upstream_commit.expect("[pins.llama_cpp].commit missing");
        let upstream_tag = upstream_tag.expect("[pins.llama_cpp].tag missing");
        assert_eq!(upstream_commit.len(), 40);

        let pin_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../llm/llama.pin");
        let pin_text = std::fs::read_to_string(&pin_path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", pin_path.display()));
        let mut pin_commit = None::<String>;
        let mut pin_tag = None::<String>;
        for raw_line in pin_text.lines() {
            let line = raw_line.trim();
            if let Some(val) = line.strip_prefix("commit=") {
                pin_commit = Some(val.trim().to_ascii_lowercase());
            } else if let Some(val) = line.strip_prefix("tag=") {
                pin_tag = Some(val.trim().to_owned());
            }
        }
        assert_eq!(
            upstream_commit,
            pin_commit.expect("commit= missing from crates/llm/llama.pin"),
            "UPSTREAM-PINS.toml [pins.llama_cpp].commit must stay locked to crates/llm/llama.pin"
        );
        assert_eq!(
            upstream_tag,
            pin_tag.expect("tag= missing from crates/llm/llama.pin"),
            "UPSTREAM-PINS.toml [pins.llama_cpp].tag must stay locked to crates/llm/llama.pin"
        );
    }

    #[test]
    fn tma_gemm_kernels_have_zero_device_param_rings_or_host_sync() {
        let csrc_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("csrc");
        let files = [
            "custom/gemm_fp8_gated_residual_tma.cu",
            "adapted/gemm_fp8_tma.cu",
            "adapted/gemm_fp8_tma_windows.cu",
            "custom/gemm_nvfp4_tcgen05.cu",
        ];
        let forbidden = [
            "param_ring",
            "g_evt_sm120_param_ring",
            "g_win_fp8_param_ring",
            "g_nvfp4_sm100_param_ring",
            "cudaDeviceSynchronize",
            "cudaStreamSynchronize",
            "cudaGetSymbolAddress",
            "cudaEventCreateWithFlags",
            "cudaEventRecord",
        ];
        for rel in files {
            let path = csrc_dir.join(rel);
            let src = std::fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
            for pat in forbidden {
                assert!(
                    !src.contains(pat),
                    "{rel} must not contain `{pat}` (breaks CUDA Graph capture/replay)"
                );
            }
            for (idx, line) in src.lines().enumerate() {
                let code = line.split("//").next().unwrap_or("");
                assert!(
                    !code.contains("__device__ alignas("),
                    "{rel}:{} declares a mutable __device__ global array (breaks CUDA Graph replay)",
                    idx + 1
                );
            }
        }
    }

    #[test]
    fn cudnn_fe_shim_enforces_numeric_notes_caller_workspace_and_total_cap() {
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let repo_root = manifest_dir
            .parent()
            .and_then(Path::parent)
            .expect("crates/strassen-kernels must sit two levels below repo root");

        // 1. Static source invariants on `csrc/shims/cudnn_fe.cpp` (P0.37 / Owner decision 2026-12-20).
        let cudnn_src = std::fs::read_to_string(manifest_dir.join("csrc/shims/cudnn_fe.cpp"))
            .expect("failed to read csrc/shims/cudnn_fe.cpp");

        // Disallowed numeric notes and total workspace cap MUST run strictly AFTER
        // `create_execution_plans` and BEFORE `check_support`. Runtime compilation is permitted
        // (cached in `PlanCache` so compilation happens once at prepare/warm time).
        let create_pos = cudnn_src
            .find("graph.create_execution_plans(")
            .expect("cudnn_fe.cpp must call graph.create_execution_plans");
        let numeric_pos = cudnn_src
            .find("graph.deselect_numeric_notes(")
            .expect("cudnn_fe.cpp must filter disallowed numerical notes before check_support");
        let ws_cap_pos = cudnn_src
            .find("graph.deselect_workspace_greater_than(max_total_ws_bytes - fe_ws)")
            .expect("cudnn_fe.cpp must cap TOTAL workspace (engine + fe_workspace_size)");
        let check_pos = cudnn_src
            .find("graph.check_support()")
            .expect("cudnn_fe.cpp must call graph.check_support()");
        let build_pos = cudnn_src
            .find("graph.build_plans(")
            .expect("cudnn_fe.cpp must call graph.build_plans");
        let inspect_num_pos = cudnn_src
            .find("graph.selected_numeric_notes(")
            .expect("cudnn_fe.cpp must inspect selected plan numerical notes after build_plans");
        assert!(
            create_pos < numeric_pos && numeric_pos < check_pos,
            "deselect_numeric_notes must run AFTER create_execution_plans and BEFORE check_support"
        );
        assert!(
            create_pos < ws_cap_pos && ws_cap_pos < check_pos,
            "deselect_workspace_greater_than(max_total_ws_bytes - fe_ws) must run AFTER create_execution_plans and BEFORE check_support"
        );
        assert!(
            build_pos < inspect_num_pos,
            "selected_numeric_notes post-build verification must run AFTER build_plans"
        );
        assert!(
            !cudnn_src.contains("RUNTIME_COMPILATION"),
            "cudnn_fe.cpp must allow cuDNN runtime-compiled engines (Owner decision 2026-12-20)"
        );

        let forbidden_cudnn_cpp = [
            "SharedBufGuard",
            "SharedBufState",
            "cudnn_set_external_workspace",
            "cudnn_clear_external_workspace",
            "cudnn_release_scratch",
            "cudnn_scratch_generation",
            "cudaEventCreateWithFlags",
            "cudaEventRecord",
            "cudaStreamWaitEvent",
        ];
        for pat in forbidden_cudnn_cpp {
            assert!(
                !cudnn_src.contains(pat),
                "cudnn_fe.cpp must not contain forbidden shared-workspace/event symbol `{pat}`"
            );
        }

        // 2. `kernels.toml` + codegen sync check + every cuDNN execute slot accepts explicit workspace.
        let spec_path = manifest_dir.join("kernels.toml");
        let spec = strassen_kernels_codegen::load_spec_from_path(&spec_path)
            .expect("kernels.toml must parse cleanly");
        assert_eq!(
            strassen_kernels_codegen::compute_schema_hash(&spec),
            SIDECAR_SCHEMA_HASH,
            "compiled-in SIDECAR_SCHEMA_HASH drifted from kernels.toml"
        );
        let generated_rust = strassen_kernels_codegen::generate_rust(&spec)
            .expect("strassen-kernels-codegen generate_rust must succeed");
        assert!(
            generated_rust.contains(&format!(
                "pub const KERNEL_TABLE_SLOT_COUNT: usize = {KERNEL_TABLE_SLOT_COUNT};"
            )),
            "generated KERNEL_TABLE_SLOT_COUNT drifted from compiled-in constant"
        );
        for k in &spec.kernels {
            assert!(
                !matches!(
                    k.name.as_str(),
                    "cudnn_set_external_workspace"
                        | "cudnn_clear_external_workspace"
                        | "cudnn_release_scratch"
                        | "cudnn_scratch_generation"
                ),
                "retired shared-workspace ABI slot `{}` must stay removed from kernels.toml",
                k.name
            );
            if k.group == "cudnn"
                && !k.name.ends_with("_available")
                && !k.name.ends_with("_prepare")
                && !k.name.ends_with("_prepare_desc")
                && !k.name.ends_with("_workspace_bytes")
                && !k.name.ends_with("_compile_stats")
                && !k.name.ends_with("_set_cache_dir")
            {
                let arg_names: Vec<&str> = k.args.iter().map(|a| a.name.as_str()).collect();
                assert!(
                    arg_names.contains(&"workspace") && arg_names.contains(&"workspace_bytes"),
                    "cuDNN execute slot `{}` must accept explicit (workspace, workspace_bytes); got args {arg_names:?}",
                    k.name
                );
            }
        }
        // P1.6 invariants: lock-free per-key compile, handle pool, UBJSON disk cache, compile_ms stats.
        for pat in ["struct InFlightBuild", "get_or_build_plan(", "exec_handles", "build_handles", "steady_clock::now()", "cudnn_compile_stats(", "cudnn_set_cache_dir(", "serialize(blob, false)", "deserialize(handle, blob, false, false)", "std::filesystem::rename("] {
            assert!(cudnn_src.contains(pat), "cudnn_fe.cpp missing P1.6 invariant `{pat}`");
        }
        assert!(!cudnn_src.contains("get_or_build_plan_locked") && !cudnn_src.contains("CUDNN_FRONTEND_SKIP_JSON_LIB"));

        // 3. Driver-only missing-NVRTC classification (`P1.7`): classify missing NVRTC / optional
        //    cuDNN sublibraries as `Unsupported` (801, cached) AFTER checking OOM.
        let oom_pos = cudnn_src.find("if (message_looks_like_oom(msg)) return PlanStatus::Oom;")
            .expect("cudnn_fe.cpp must check OOM before missing-NVRTC classification");
        let nvrtc_code_pos = cudnn_src.find("case fe::error_code_t::NVRTC_COMPILATION_FAILED:")
            .expect("cudnn_fe.cpp must classify NVRTC_COMPILATION_FAILED as Unsupported");
        let nvrtc_msg_pos = cudnn_src.find("if (message_indicates_missing_nvrtc_or_sublibrary(msg)")
            .expect("cudnn_fe.cpp must classify missing NVRTC/sublibrary errors as Unsupported");
        assert!(oom_pos < nvrtc_code_pos && oom_pos < nvrtc_msg_pos);
        for pat in ["\"libnvrtc\"", "\"SUBLIBRARY_LOADING_FAILED\"", "\"SUBLIBRARY_UNAVAILABLE\"", "\"RUNTIME_PREREQUISITE_MISSING\""] {
            assert!(cudnn_src.contains(pat), "cudnn_fe.cpp missing driver-only marker {pat}");
        }

        // 4. Trampoline sibling discovery: resolve Linux `/proc/self/fd/` & preload Windows NVRTC.
        let trampoline_src = std::fs::read_to_string(manifest_dir.join("csrc/shims/cudnn_dlopen_trampoline.cpp"))
            .expect("failed to read csrc/shims/cudnn_dlopen_trampoline.cpp");
        assert!(trampoline_src.contains("readlink(") && trampoline_src.contains("/proc/self/fd/"));
        assert!(trampoline_src.contains("nvrtc-builtins64_*.dll") && trampoline_src.contains("nvrtc64_*.dll"));

        // 5. Workflow bundle guards (`P1.7`): ship cuDNN runtime-compiled engines + CUDA 13.2
        //    NVRTC in runtime archives while keeping per-SM sidecars free of NVRTC linkage.
        let build_llama = std::fs::read_to_string(repo_root.join(".github/workflows/_build-llama.yaml"))
            .expect("failed to read .github/workflows/_build-llama.yaml");
        assert!(
            build_llama.contains("libcudnn_engines_precompiled.so.9")
                && build_llama.contains("cudnn_engines_precompiled64_9.dll")
                && build_llama.contains("libcudnn_engines_runtime_compiled.so.9")
                && build_llama.contains("cudnn_engines_runtime_compiled64_9.dll"),
            "_build-llama.yaml must ship precompiled & runtime-compiled cuDNN 9 engine libraries"
        );
        assert!(
            build_llama.contains("libnvrtc.so.13")
                && build_llama.contains("libnvrtc-builtins.so.13.2")
                && build_llama.contains("nvrtc64_130_0.dll")
                && build_llama.contains("nvrtc-builtins64_132.dll"),
            "_build-llama.yaml must bundle CUDA NVRTC runtime libraries alongside cuDNN"
        );
        assert!(
            !build_llama.contains("unexpected NVRTC library bundled")
                && !build_llama.contains("Unexpected NVRTC DLL bundled"),
            "_build-llama.yaml must not contain the obsolete NVRTC exclusion guard"
        );

        let build_kernels = std::fs::read_to_string(repo_root.join(".github/workflows/_build-kernels.yaml"))
            .expect("failed to read .github/workflows/_build-kernels.yaml");
        assert!(build_kernels.contains("nvrtc"), "_build-kernels.yaml must keep sidecars free of NVRTC");
        let verify_sidecar = std::fs::read_to_string(manifest_dir.join("cmake/verify_sidecar.cmake"))
            .expect("failed to read cmake/verify_sidecar.cmake");
        assert!(verify_sidecar.contains("libnvrtc"), "verify_sidecar.cmake must keep forbidding libnvrtc linkage");
    }

    #[test]
    fn tile_blend_linear_dims_and_new_kernel_contracts() {
        // [B, C, T, H, W] vertical (axis=3), horizontal (axis=4), and temporal (axis=2) seams.
        assert_eq!(
            TileBlendLinearDims::from_shapes(&[1, 3, 16, 64, 512], &[1, 3, 16, 512, 512], 3, 64)
                .unwrap(),
            TileBlendLinearDims {
                outer: 48,
                a_len: 64,
                b_len: 512,
                inner: 512,
                extent: 64,
            }
        );
        assert_eq!(
            TileBlendLinearDims::from_shapes(&[1, 3, 16, 512, 64], &[1, 3, 16, 512, 512], 4, 64)
                .unwrap(),
            TileBlendLinearDims {
                outer: 48 * 512,
                a_len: 64,
                b_len: 512,
                inner: 1,
                extent: 64,
            }
        );
        assert_eq!(
            TileBlendLinearDims::from_shapes(&[1, 3, 12, 512, 512], &[1, 3, 16, 512, 512], 2, 8)
                .unwrap(),
            TileBlendLinearDims {
                outer: 3,
                a_len: 12,
                b_len: 16,
                inner: 512 * 512,
                extent: 8,
            }
        );
        // [B, T, H, W, C] channels-last vertical & horizontal seams with extent clamping.
        assert_eq!(
            TileBlendLinearDims::from_shapes(&[1, 16, 32, 512, 3], &[1, 16, 512, 512, 3], 2, 64)
                .unwrap(),
            TileBlendLinearDims {
                outer: 16,
                a_len: 32,
                b_len: 512,
                inner: 512 * 3,
                extent: 32,
            }
        );
        assert!(TileBlendLinearDims::from_shapes(&[1, 3, 16, 64], &[1, 3, 16, 64, 64], 3, 8).is_err());
        assert!(TileBlendLinearDims::from_shapes(&[1, 3, 16, 64, 512], &[1, 3, 16, 512, 256], 3, 64).is_err());
        assert!(TileBlendLinearDims::from_shapes(&[1, 3, 16, 64, 512], &[1, 3, 16, 512, 512], 5, 64).is_err());

        // Static source contract checks for INT8 fusion, Sol protected prefix, and tile blend.
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let int8_norm_src = std::fs::read_to_string(
            manifest_dir.join("csrc/custom/residual_rms_norm_adaln_quantize.cu"),
        )
        .expect("read residual_rms_norm_adaln_quantize.cu");
        assert!(int8_norm_src.contains("residual_rms_norm_adaln_quantize_int8("));
        assert!(int8_norm_src.contains("rms_norm_adaln_quantize_int8("));
        assert!(int8_norm_src.contains("h256_rotate_values("));
        assert!(int8_norm_src.contains("kInt8ConvRotMinScale = 1e-12f"));

        let ck_src = std::fs::read_to_string(manifest_dir.join("csrc/shims/comfy_kitchen.cu"))
            .expect("read comfy_kitchen.cu");
        assert!(ck_src.contains("const int rem_sink_q = (sink_q_tokens > eff_q_start) ? (sink_q_tokens - eff_q_start) : 0;"));
        assert!(ck_src.contains("const int sink_q_end = (raw_sink_q < num_q_blk) ? raw_sink_q : num_q_blk;"));

        let tile_src = std::fs::read_to_string(manifest_dir.join("csrc/custom/tile_blend.cu"))
            .expect("read tile_blend.cu");
        assert!(tile_src.contains("tile_blend_linear_bf16("));
        assert!(tile_src.contains("tile_blend_linear_bf16_vec8_kernel"));
        assert!(tile_src.contains("tile_blend_linear_bf16_scalar_kernel"));
        assert!(tile_src.contains("__fdiv_rn("));
    }
}
