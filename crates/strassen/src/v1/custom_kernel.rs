//! Safe, `#![forbid(unsafe_code)]` data-only custom GPU kernel module loader and validated
//! handle launcher (`strassen::custom_kernel`, `#4591`).
//!
//! Security & safety invariants:
//! - **Data-only binaries**: accepts only validated `.fatbin` (`0xBA55ED50`), ELF `.cubin`
//!   (`\x7fELF`), ASCII PTX (`.version`/`.target`), or Apple `.metallib` (`MTLB`) payloads under
//!   [`MAX_CUSTOM_KERNEL_MODULE_BYTES`]. Never loads arbitrary host native code (`.so`/`.dll`).
//! - **Validated tensor handles only**: every [`KernelArg::Tensor`] / [`KernelArg::TensorMut`] is
//!   checked for live scratch epoch, owning [`Engine`] membership, and allocation bounds before
//!   unpacking its real `CUdeviceptr` / `MTLBuffer`. Raw integer pointer arithmetic from `.wasm`
//!   guests is impossible.
//! - **RAII cleanup**: underlying GPU modules (`CUmodule` / `MTLLibrary`) are unloaded cleanly on
//!   drop via `cuModuleUnload` / Objective-C `release`.
//! - **Localized FFI**: all `unsafe` driver calls remain strictly confined to audited
//!   `crates/strassen/src/cuda_ffi.rs` and `crates/strassen/src/metal_ffi.rs`.

#![forbid(unsafe_code)]

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::v1::engine::{Engine, EngineBackend};
use crate::v1::tensor::{StorageRef, Tensor};
use crate::{Error, Result};

/// Maximum permitted custom GPU kernel module payload size (64 MiB).
pub const MAX_CUSTOM_KERNEL_MODULE_BYTES: usize = 64 * 1024 * 1024;
/// Maximum number of kernel arguments accepted by a single launch.
pub const MAX_CUSTOM_KERNEL_ARGS: usize = 64;
/// Maximum number of compute buffer/bytes argument slots supported on Apple Metal (`0..=30`).
pub const MAX_METAL_KERNEL_ARGS: usize = 31;
/// Maximum byte length of a kernel function entrypoint name.
pub const MAX_CUSTOM_KERNEL_NAME_BYTES: usize = 256;
/// Maximum threads per block / threadgroup accepted by [`LaunchConfig`].
pub const MAX_THREADS_PER_BLOCK: u32 = 1024;
/// Minimum Apple `.metallib` header size (version + platform + file size + section table header).
const MIN_METALLIB_HEADER_BYTES: usize = 88;
/// ELF `e_machine` constant for NVIDIA CUDA (`EM_CUDA`).
const ELF_MACHINE_CUDA: u16 = 190;

/// NVIDIA `.fatbin` header magic (`0xBA55ED50` little-endian).
pub const FATBIN_MAGIC: [u8; 4] = 0xBA55_ED50_u32.to_le_bytes();
/// ELF `.cubin` header magic (`\x7fELF`).
pub const ELF_CUBIN_MAGIC: [u8; 4] = *b"\x7fELF";
/// Apple `.metallib` header magic (`MTLB`).
pub const METALLIB_MAGIC: [u8; 4] = *b"MTLB";

/// Detected binary/IR format of a validated custom GPU kernel module.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum CustomKernelFormat {
    /// NVIDIA fatbin container (prebuilt CUBINs + optional PTX driver-JIT fallback).
    Fatbin,
    /// Single-architecture NVIDIA ELF cubin binary.
    Cubin,
    /// NVIDIA PTX ASCII intermediate assembly (JIT-compiled by the CUDA driver).
    Ptx,
    /// Precompiled Apple Silicon Metal library (`.metallib`).
    Metallib,
}

impl CustomKernelFormat {
    /// Whether this module targets NVIDIA CUDA.
    #[inline]
    pub const fn is_cuda(self) -> bool {
        matches!(self, Self::Fatbin | Self::Cubin | Self::Ptx)
    }

    /// Whether this module targets Apple Metal.
    #[inline]
    pub const fn is_metal(self) -> bool {
        matches!(self, Self::Metallib)
    }
}

/// Validated 3D compute launch geometry and dynamic shared-memory configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaunchConfig {
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared_mem_bytes: u32,
}

impl LaunchConfig {
    /// Construct and validate a 3D kernel launch configuration.
    pub fn new(grid: [u32; 3], block: [u32; 3], shared_mem_bytes: u32) -> Result<Self> {
        let cfg = Self {
            grid,
            block,
            shared_mem_bytes,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Construct a 1D launch configuration covering `total_threads` with `block_size` threads per block.
    pub fn linear_1d(total_threads: u32, block_size: u32, shared_mem_bytes: u32) -> Result<Self> {
        if total_threads == 0 {
            return Err(Error::Config(
                "custom kernel linear_1d total_threads must be non-zero".into(),
            ));
        }
        if block_size == 0 || block_size > MAX_THREADS_PER_BLOCK {
            return Err(Error::Config(format!(
                "custom kernel block_size {block_size} must be in 1..={MAX_THREADS_PER_BLOCK}"
            )));
        }
        let grid_x = total_threads.div_ceil(block_size);
        Self::new([grid_x, 1, 1], [block_size, 1, 1], shared_mem_bytes)
    }

    /// Validate non-zero grid/block dimensions and total threads-per-block cap.
    pub fn validate(&self) -> Result<()> {
        if self.grid.contains(&0) {
            return Err(Error::Config(format!(
                "custom kernel grid dimensions {:?} must all be non-zero",
                self.grid
            )));
        }
        if self.block.contains(&0) {
            return Err(Error::Config(format!(
                "custom kernel block dimensions {:?} must all be non-zero",
                self.block
            )));
        }
        let threads_per_block = self.block[0]
            .checked_mul(self.block[1])
            .and_then(|v| v.checked_mul(self.block[2]))
            .ok_or_else(|| Error::Config("custom kernel block thread count overflow".into()))?;
        if threads_per_block > MAX_THREADS_PER_BLOCK {
            return Err(Error::Config(format!(
                "custom kernel block {:?} ({threads_per_block} threads) exceeds limit {MAX_THREADS_PER_BLOCK}",
                self.block
            )));
        }
        Ok(())
    }
}

/// Safe kernel parameter value passed to [`CustomKernelModule::launch`].
///
/// Device buffer arguments must be passed as Strassen [`Tensor`] handles so the host validates
/// owning [`Engine`] membership, live scratch epochs, and allocation bounds before unpacking the
/// underlying device pointer.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum KernelArg {
    /// Read-only or general device tensor handle belonging to the target [`Engine`].
    Tensor(Tensor),
    /// Mutable output device tensor handle belonging to the target [`Engine`] (rejects immutable
    /// weights and host buffers).
    TensorMut(Tensor),
    I32(i32),
    U32(u32),
    I64(i64),
    U64(u64),
    F32(f32),
    F64(f64),
}

/// Validate a custom GPU kernel function name before passing it to the GPU driver.
pub fn validate_kernel_name(name: &str) -> Result<()> {
    if name.is_empty() || name.len() > MAX_CUSTOM_KERNEL_NAME_BYTES {
        return Err(Error::Config(format!(
            "custom kernel name length {} must be in 1..={MAX_CUSTOM_KERNEL_NAME_BYTES}",
            name.len()
        )));
    }
    if !name
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'$'))
    {
        return Err(Error::Config(format!(
            "custom kernel name {name:?} contains disallowed characters"
        )));
    }
    Ok(())
}

/// Detect and validate a data-only custom GPU kernel payload before passing it to a GPU driver.
///
/// Enforces [`MAX_CUSTOM_KERNEL_MODULE_BYTES`] and validates exact format headers:
/// - NVIDIA `.fatbin`: magic `0xBA55ED50` + valid header size (`>= 16` and `<= payload.len()`).
/// - NVIDIA ELF `.cubin`: magic `\x7fELF` (`>= 16` bytes).
/// - Apple `.metallib`: magic `MTLB` (`>= 16` bytes).
/// - NVIDIA PTX ASCII: valid printable ASCII UTF-8 (optional single trailing NUL) containing both
///   `.version` and `.target` directives at token boundaries.
pub fn detect_and_validate_kernel_module(bytes: &[u8]) -> Result<CustomKernelFormat> {
    if bytes.len() < 4 {
        return Err(Error::Config(format!(
            "custom GPU kernel module is too small ({} bytes; minimum 4 bytes)",
            bytes.len()
        )));
    }
    if bytes.len() > MAX_CUSTOM_KERNEL_MODULE_BYTES {
        return Err(Error::Config(format!(
            "custom GPU kernel module size {} bytes exceeds {} MiB cap",
            bytes.len(),
            MAX_CUSTOM_KERNEL_MODULE_BYTES / (1024 * 1024)
        )));
    }

    let magic: [u8; 4] = [bytes[0], bytes[1], bytes[2], bytes[3]];
    if magic == FATBIN_MAGIC {
        validate_fatbin_header(bytes)?;
        return Ok(CustomKernelFormat::Fatbin);
    }

    if magic == ELF_CUBIN_MAGIC {
        validate_elf_cubin_header(bytes)?;
        return Ok(CustomKernelFormat::Cubin);
    }

    if magic == METALLIB_MAGIC {
        validate_metallib_header(bytes)?;
        return Ok(CustomKernelFormat::Metallib);
    }

    // Fallback: validate ASCII PTX source (optional single trailing NUL terminator).
    let trimmed = bytes.strip_suffix(b"\0").unwrap_or(bytes);
    if !trimmed.is_empty()
        && !trimmed.contains(&0)
        && trimmed
            .iter()
            .all(|&b| b.is_ascii_graphic() || b.is_ascii_whitespace())
        && let Ok(text) = std::str::from_utf8(trimmed)
        && has_ptx_directive(text, ".version")
        && has_ptx_directive(text, ".target")
    {
        return Ok(CustomKernelFormat::Ptx);
    }

    Err(Error::Config(
        "unrecognized custom GPU kernel module format: expected NVIDIA .fatbin (0xBA55ED50), ELF .cubin (\\x7fELF), ASCII PTX (.version/.target), or Apple .metallib (MTLB)"
            .into(),
    ))
}

fn validate_fatbin_header(bytes: &[u8]) -> Result<()> {
    if bytes.len() < 16 {
        return Err(Error::Config(format!(
            "truncated NVIDIA .fatbin header ({} bytes; expected >= 16)",
            bytes.len()
        )));
    }
    let header_size = u16::from_le_bytes([bytes[6], bytes[7]]) as u64;
    let fat_size = u64::from_le_bytes([
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
    ]);
    let total = header_size
        .checked_add(fat_size)
        .ok_or_else(|| Error::Config("NVIDIA .fatbin header_size + fat_size overflow".into()))?;
    if header_size < 16 || total > bytes.len() as u64 {
        return Err(Error::Config(format!(
            "invalid NVIDIA .fatbin header (header_size={header_size}, fat_size={fat_size}) exceeds {}-byte payload",
            bytes.len()
        )));
    }
    Ok(())
}

fn validate_elf_cubin_header(bytes: &[u8]) -> Result<()> {
    if bytes.len() < 52 {
        return Err(Error::Config(format!(
            "truncated ELF .cubin header ({} bytes; expected >= 52)",
            bytes.len()
        )));
    }
    let ei_class = bytes[4];
    let ei_data = bytes[5];
    if ei_data != 1 {
        return Err(Error::Config(format!(
            "unsupported ELF .cubin endianness ei_data={ei_data} (expected little-endian 1)"
        )));
    }
    let e_machine = u16::from_le_bytes([bytes[18], bytes[19]]);
    if e_machine != ELF_MACHINE_CUDA {
        return Err(Error::Config(format!(
            "ELF binary is not a CUDA .cubin (e_machine={e_machine}, expected EM_CUDA={ELF_MACHINE_CUDA})"
        )));
    }
    let len_u64 = bytes.len() as u64;
    let (min_ehsize, e_phoff, e_shoff, e_ehsize, e_phentsize, e_phnum, e_shentsize, e_shnum) =
        match ei_class {
            1 => {
                // ELF32 header (52 bytes)
                let e_phoff =
                    u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]) as u64;
                let e_shoff =
                    u32::from_le_bytes([bytes[32], bytes[33], bytes[34], bytes[35]]) as u64;
                let e_ehsize = u16::from_le_bytes([bytes[40], bytes[41]]);
                let e_phentsize = u16::from_le_bytes([bytes[42], bytes[43]]);
                let e_phnum = u16::from_le_bytes([bytes[44], bytes[45]]);
                let e_shentsize = u16::from_le_bytes([bytes[46], bytes[47]]);
                let e_shnum = u16::from_le_bytes([bytes[48], bytes[49]]);
                (
                    52u16,
                    e_phoff,
                    e_shoff,
                    e_ehsize,
                    e_phentsize,
                    e_phnum,
                    e_shentsize,
                    e_shnum,
                )
            }
            2 => {
                // ELF64 header (64 bytes)
                if bytes.len() < 64 {
                    return Err(Error::Config(format!(
                        "truncated ELF64 .cubin header ({} bytes; expected >= 64)",
                        bytes.len()
                    )));
                }
                let e_phoff = u64::from_le_bytes([
                    bytes[32], bytes[33], bytes[34], bytes[35], bytes[36], bytes[37], bytes[38],
                    bytes[39],
                ]);
                let e_shoff = u64::from_le_bytes([
                    bytes[40], bytes[41], bytes[42], bytes[43], bytes[44], bytes[45], bytes[46],
                    bytes[47],
                ]);
                let e_ehsize = u16::from_le_bytes([bytes[52], bytes[53]]);
                let e_phentsize = u16::from_le_bytes([bytes[54], bytes[55]]);
                let e_phnum = u16::from_le_bytes([bytes[56], bytes[57]]);
                let e_shentsize = u16::from_le_bytes([bytes[58], bytes[59]]);
                let e_shnum = u16::from_le_bytes([bytes[60], bytes[61]]);
                (
                    64u16,
                    e_phoff,
                    e_shoff,
                    e_ehsize,
                    e_phentsize,
                    e_phnum,
                    e_shentsize,
                    e_shnum,
                )
            }
            other => {
                return Err(Error::Config(format!(
                    "unsupported ELF .cubin class ei_class={other} (expected 1 or 2)"
                )));
            }
        };

    if e_ehsize < min_ehsize || (e_ehsize as u64) > len_u64 {
        return Err(Error::Config(format!(
            "invalid ELF .cubin e_ehsize={e_ehsize} for {}-byte payload",
            bytes.len()
        )));
    }
    if e_phnum > 0 {
        let ph_bytes = (e_phnum as u64)
            .checked_mul(e_phentsize as u64)
            .ok_or_else(|| Error::Config("ELF .cubin program header size overflow".into()))?;
        let ph_end = e_phoff
            .checked_add(ph_bytes)
            .ok_or_else(|| Error::Config("ELF .cubin program header offset overflow".into()))?;
        if e_phentsize == 0 || e_phoff == 0 || ph_end > len_u64 {
            return Err(Error::Config(format!(
                "ELF .cubin program header table [{e_phoff}..{ph_end}) exceeds {}-byte payload",
                bytes.len()
            )));
        }
    }
    if e_shnum > 0 {
        let sh_bytes = (e_shnum as u64)
            .checked_mul(e_shentsize as u64)
            .ok_or_else(|| Error::Config("ELF .cubin section header size overflow".into()))?;
        let sh_end = e_shoff
            .checked_add(sh_bytes)
            .ok_or_else(|| Error::Config("ELF .cubin section header offset overflow".into()))?;
        if e_shentsize == 0 || e_shoff == 0 || sh_end > len_u64 {
            return Err(Error::Config(format!(
                "ELF .cubin section header table [{e_shoff}..{sh_end}) exceeds {}-byte payload",
                bytes.len()
            )));
        }
    }
    Ok(())
}

fn validate_metallib_header(bytes: &[u8]) -> Result<()> {
    if bytes.len() < MIN_METALLIB_HEADER_BYTES {
        return Err(Error::Config(format!(
            "truncated Apple .metallib header ({} bytes; expected >= {MIN_METALLIB_HEADER_BYTES})",
            bytes.len()
        )));
    }
    let file_size = u64::from_le_bytes([
        bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
    ]);
    if file_size < MIN_METALLIB_HEADER_BYTES as u64 || file_size > bytes.len() as u64 {
        return Err(Error::Config(format!(
            "invalid Apple .metallib file_size={file_size} for {}-byte payload",
            bytes.len()
        )));
    }
    Ok(())
}

fn has_ptx_directive(text: &str, directive: &str) -> bool {
    text.lines().any(|line| {
        let stripped = line.trim_start();
        if let Some(rest) = stripped.strip_prefix(directive) {
            rest.is_empty() || rest.as_bytes().first().is_some_and(u8::is_ascii_whitespace)
        } else {
            false
        }
    })
}

/// Validate that every [`KernelArg`] in `args` is well-formed and that every tensor handle
/// belongs to `engine`'s active device and allocations.
pub fn validate_kernel_args(engine: &Arc<Engine>, args: &[KernelArg]) -> Result<()> {
    if args.len() > MAX_CUSTOM_KERNEL_ARGS {
        return Err(Error::Config(format!(
            "custom kernel argument count {} exceeds maximum {MAX_CUSTOM_KERNEL_ARGS}",
            args.len()
        )));
    }
    for (idx, arg) in args.iter().enumerate() {
        match arg {
            KernelArg::Tensor(tensor) => {
                validate_tensor_arg(engine, tensor, false, idx)?;
            }
            KernelArg::TensorMut(tensor) => {
                validate_tensor_arg(engine, tensor, true, idx)?;
            }
            KernelArg::I32(_)
            | KernelArg::U32(_)
            | KernelArg::I64(_)
            | KernelArg::U64(_)
            | KernelArg::F32(_)
            | KernelArg::F64(_) => {}
        }
    }
    Ok(())
}

fn validate_tensor_arg(
    engine: &Arc<Engine>,
    tensor: &Tensor,
    mutable: bool,
    arg_idx: usize,
) -> Result<()> {
    tensor.validate_live()?;
    if mutable {
        match tensor.storage() {
            StorageRef::Host(_) => {
                return Err(Error::Config(format!(
                    "custom kernel arg[{arg_idx}] mutable tensor cannot be backed by immutable StorageRef::Host"
                )));
            }
            StorageRef::Weight(ws) => {
                return Err(Error::Config(format!(
                    "custom kernel arg[{arg_idx}] mutable tensor cannot overwrite immutable StorageRef::Weight ({:?})",
                    ws.key
                )));
            }
            StorageRef::Scratch { .. } | StorageRef::Persistent(_) => {}
        }
    }
    if matches!(tensor.storage(), StorageRef::Host(_)) {
        return Err(Error::Config(format!(
            "custom kernel arg[{arg_idx}] cannot pass a Host-only Tensor directly to a GPU kernel; upload to the target Engine first"
        )));
    }
    match &engine.backend {
        EngineBackend::Cpu(cpu) => match tensor.storage() {
            StorageRef::Scratch {
                arena_id,
                byte_offset,
                ..
            } => {
                let start = byte_offset
                    .checked_add(tensor.view_byte_offset())
                    .ok_or_else(|| Error::Schedule("scratch byte offset overflow".into()))?;
                let span = tensor.storage_span_bytes()?;
                cpu.validate_scratch_span(*arena_id, start, span)?;
            }
            StorageRef::Persistent(handle) => {
                if handle.cpu_buf().is_none() {
                    return Err(Error::Schedule(format!(
                        "custom kernel arg[{arg_idx}] persistent tensor id={} has no backing on this Engine",
                        handle.id()
                    )));
                }
            }
            StorageRef::Weight(_) => {}
            StorageRef::Host(_) => unreachable!("Host rejected above"),
        },
        EngineBackend::DryRun(_) => {}
        #[cfg(feature = "cuda")]
        EngineBackend::Cuda(cuda) => {
            if let StorageRef::Persistent(handle) = tensor.storage()
                && !handle
                    .owner_engine()
                    .is_some_and(|owner| Arc::ptr_eq(owner, engine))
            {
                return Err(Error::Schedule(format!(
                    "custom kernel arg[{arg_idx}] persistent tensor id={} does not belong to this CUDA Engine",
                    handle.id()
                )));
            }
            let _ = cuda.resolve_va(tensor)?;
        }
        #[cfg(feature = "metal")]
        EngineBackend::Metal(metal) => {
            if let StorageRef::Persistent(handle) = tensor.storage()
                && !handle
                    .owner_engine()
                    .is_some_and(|owner| Arc::ptr_eq(owner, engine))
            {
                return Err(Error::Schedule(format!(
                    "custom kernel arg[{arg_idx}] persistent tensor id={} does not belong to this Metal Engine",
                    handle.id()
                )));
            }
            if mutable {
                let _ = metal.resolve_tensor_mut(tensor)?;
            } else {
                let _ = metal.resolve_tensor(tensor)?;
            }
        }
    }
    Ok(())
}

#[derive(Debug)]
enum CustomKernelBackend {
    #[cfg(feature = "cuda")]
    Cuda(crate::cuda_ffi::CudaCustomModule),
    #[cfg(feature = "metal")]
    Metal(crate::metal_ffi::MetalCustomLibrary),
    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    #[allow(dead_code)]
    Unsupported,
}

/// Loaded data-only custom GPU kernel module bound to a single [`Engine`]'s active device context.
///
/// Field declaration order is load-bearing: `backend` (`CudaCustomModule` / `MetalCustomLibrary`)
/// is declared BEFORE `engine` so the GPU module is ALWAYS synchronized and unloaded
/// (`cuModuleUnload` / `MTLLibrary` release) while `engine`'s GPU context is still alive.
#[derive(Debug)]
pub struct CustomKernelModule {
    backend: CustomKernelBackend,
    engine: Arc<Engine>,
    format: CustomKernelFormat,
    module_bytes_len: usize,
}

impl CustomKernelModule {
    /// Validate and load a data-only custom GPU kernel payload (`.fatbin`, `.cubin`, `.ptx`, or
    /// `.metallib`) onto `engine`'s active GPU context.
    pub fn load(engine: Arc<Engine>, bytes: &[u8]) -> Result<Self> {
        let format = detect_and_validate_kernel_module(bytes)?;
        let module_bytes_len = bytes.len();
        match &engine.backend {
            EngineBackend::Cpu(_) | EngineBackend::DryRun(_) => Err(Error::Unsupported(format!(
                "custom GPU kernel execution ({format:?}) requires a live CUDA or Metal Engine"
            ))),
            #[cfg(feature = "cuda")]
            EngineBackend::Cuda(cuda) => {
                if !format.is_cuda() {
                    return Err(Error::Unsupported(format!(
                        "custom kernel format {format:?} cannot be loaded on a CUDA Engine"
                    )));
                }
                let nul_owned;
                let image = if format == CustomKernelFormat::Ptx && !bytes.ends_with(b"\0") {
                    nul_owned = [bytes, b"\0"].concat();
                    nul_owned.as_slice()
                } else {
                    bytes
                };
                let loaded = crate::cuda_ffi::CudaCustomModule::load_data(
                    cuda.driver_arc(),
                    cuda.context_handle(),
                    cuda.compute_stream(),
                    image,
                )?;
                Ok(Self {
                    backend: CustomKernelBackend::Cuda(loaded),
                    engine,
                    format,
                    module_bytes_len,
                })
            }
            #[cfg(feature = "metal")]
            EngineBackend::Metal(metal) => {
                if !format.is_metal() {
                    return Err(Error::Unsupported(format!(
                        "custom kernel format {format:?} cannot be loaded on a Metal Engine"
                    )));
                }
                let loaded =
                    crate::metal_ffi::MetalCustomLibrary::load_data(metal.ctx_arc(), bytes)?;
                Ok(Self {
                    backend: CustomKernelBackend::Metal(loaded),
                    engine,
                    format,
                    module_bytes_len,
                })
            }
        }
    }

    /// Detected binary/IR format of this loaded module.
    #[inline]
    pub fn format(&self) -> CustomKernelFormat {
        self.format
    }

    /// Original validated module payload length in bytes.
    #[inline]
    pub fn module_bytes_len(&self) -> usize {
        self.module_bytes_len
    }

    /// Owning [`Engine`] whose active device/stream executes launches from this module.
    #[inline]
    pub fn engine(&self) -> &Arc<Engine> {
        &self.engine
    }

    /// Validate `fn_name`, `config`, and every [`KernelArg`] against [`Self::engine`], then launch
    /// the kernel on the engine's active GPU stream / command queue.
    pub fn launch(&self, fn_name: &str, config: LaunchConfig, args: &[KernelArg]) -> Result<()> {
        validate_kernel_name(fn_name)?;
        config.validate()?;
        validate_kernel_args(&self.engine, args)?;

        match (&self.engine.backend, &self.backend) {
            #[cfg(feature = "cuda")]
            (EngineBackend::Cuda(cuda), CustomKernelBackend::Cuda(module)) => {
                let mut cuda_args = Vec::with_capacity(args.len());
                for arg in args {
                    match arg {
                        KernelArg::Tensor(t) | KernelArg::TensorMut(t) => {
                            let va = cuda.resolve_va(t)?;
                            cuda_args.push(crate::cuda_ffi::CustomCudaArg::DevicePtr(va));
                        }
                        KernelArg::I32(v) => {
                            cuda_args.push(crate::cuda_ffi::CustomCudaArg::I32(*v))
                        }
                        KernelArg::U32(v) => {
                            cuda_args.push(crate::cuda_ffi::CustomCudaArg::U32(*v))
                        }
                        KernelArg::I64(v) => {
                            cuda_args.push(crate::cuda_ffi::CustomCudaArg::I64(*v))
                        }
                        KernelArg::U64(v) => {
                            cuda_args.push(crate::cuda_ffi::CustomCudaArg::U64(*v))
                        }
                        KernelArg::F32(v) => {
                            cuda_args.push(crate::cuda_ffi::CustomCudaArg::F32(*v))
                        }
                        KernelArg::F64(v) => {
                            cuda_args.push(crate::cuda_ffi::CustomCudaArg::F64(*v))
                        }
                    }
                }
                module.launch(
                    fn_name,
                    config.grid,
                    config.block,
                    config.shared_mem_bytes,
                    cuda.compute_stream(),
                    &cuda_args,
                )
            }
            #[cfg(feature = "metal")]
            (EngineBackend::Metal(metal), CustomKernelBackend::Metal(library)) => {
                if args.len() > MAX_METAL_KERNEL_ARGS {
                    return Err(Error::Config(format!(
                        "Metal custom kernel argument count {} exceeds maximum {MAX_METAL_KERNEL_ARGS} buffer slots",
                        args.len()
                    )));
                }
                if config.shared_mem_bytes > 0 && !config.shared_mem_bytes.is_multiple_of(16) {
                    return Err(Error::Config(format!(
                        "Metal custom kernel shared_mem_bytes ({}) must be a multiple of 16 bytes",
                        config.shared_mem_bytes
                    )));
                }
                enum OwnedMetalArg {
                    Buffer(Arc<varena::metal::MetalBufferHandle>, usize),
                    Bytes([u8; 8], usize),
                }
                let mut owned = Vec::with_capacity(args.len());
                for arg in args {
                    match arg {
                        KernelArg::Tensor(t) => {
                            let (buf, offset) = metal.resolve_tensor(t)?;
                            owned.push(OwnedMetalArg::Buffer(buf, offset));
                        }
                        KernelArg::TensorMut(t) => {
                            let (buf, offset) = metal.resolve_tensor_mut(t)?;
                            owned.push(OwnedMetalArg::Buffer(buf, offset));
                        }
                        KernelArg::I32(v) => {
                            let mut raw = [0u8; 8];
                            raw[..4].copy_from_slice(&v.to_le_bytes());
                            owned.push(OwnedMetalArg::Bytes(raw, 4));
                        }
                        KernelArg::U32(v) => {
                            let mut raw = [0u8; 8];
                            raw[..4].copy_from_slice(&v.to_le_bytes());
                            owned.push(OwnedMetalArg::Bytes(raw, 4));
                        }
                        KernelArg::I64(v) => {
                            owned.push(OwnedMetalArg::Bytes(v.to_le_bytes(), 8));
                        }
                        KernelArg::U64(v) => {
                            owned.push(OwnedMetalArg::Bytes(v.to_le_bytes(), 8));
                        }
                        KernelArg::F32(v) => {
                            let mut raw = [0u8; 8];
                            raw[..4].copy_from_slice(&v.to_le_bytes());
                            owned.push(OwnedMetalArg::Bytes(raw, 4));
                        }
                        KernelArg::F64(v) => {
                            owned.push(OwnedMetalArg::Bytes(v.to_le_bytes(), 8));
                        }
                    }
                }
                let metal_args: Vec<crate::metal_ffi::CustomMetalArg<'_>> = owned
                    .iter()
                    .map(|item| match item {
                        OwnedMetalArg::Buffer(buf, offset) => {
                            crate::metal_ffi::CustomMetalArg::Buffer {
                                buf: buf.as_ref(),
                                offset: *offset,
                            }
                        }
                        OwnedMetalArg::Bytes(raw, len) => {
                            crate::metal_ffi::CustomMetalArg::Bytes(*raw, *len)
                        }
                    })
                    .collect();
                library.dispatch(
                    fn_name,
                    config.grid,
                    config.block,
                    config.shared_mem_bytes,
                    &metal_args,
                )
            }
            _ => Err(Error::Unsupported(
                "custom GPU kernel execution requires a live CUDA or Metal Engine".into(),
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::SmArch;
    use crate::v1::ctx::StepCtx;
    use crate::v1::tensor::{DType, DimVec, PersistentHandle, WeightSlice};

    fn sample_fatbin() -> Vec<u8> {
        let mut buf = vec![0u8; 32];
        buf[0..4].copy_from_slice(&FATBIN_MAGIC);
        // version = 1
        buf[4..6].copy_from_slice(&1u16.to_le_bytes());
        // header_size = 16
        buf[6..8].copy_from_slice(&16u16.to_le_bytes());
        // payload size = 16
        buf[8..16].copy_from_slice(&16u64.to_le_bytes());
        buf
    }

    fn sample_cubin() -> Vec<u8> {
        let mut buf = vec![0u8; 128];
        buf[0..4].copy_from_slice(&ELF_CUBIN_MAGIC);
        buf[4] = 2; // ELFCLASS64
        buf[5] = 1; // ELFDATA2LSB
        buf[18..20].copy_from_slice(&ELF_MACHINE_CUDA.to_le_bytes());
        buf[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize = 64
        // 1 section header of 64 bytes starting at offset 64 (64 + 64 == 128 <= len)
        buf[40..48].copy_from_slice(&64u64.to_le_bytes()); // e_shoff
        buf[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
        buf[60..62].copy_from_slice(&1u16.to_le_bytes()); // e_shnum
        buf
    }

    fn sample_metallib() -> Vec<u8> {
        let mut buf = vec![0u8; 128];
        let buf_len = buf.len() as u64;
        buf[0..4].copy_from_slice(&METALLIB_MAGIC);
        buf[16..24].copy_from_slice(&buf_len.to_le_bytes());
        buf
    }

    fn sample_ptx() -> Vec<u8> {
        b".version 8.5\n.target sm_89\n.address_size 64\n.visible .entry noop() { ret; }\n".to_vec()
    }

    #[test]
    fn detects_valid_fatbin_cubin_ptx_and_metallib_headers() {
        assert_eq!(
            detect_and_validate_kernel_module(&sample_fatbin()).unwrap(),
            CustomKernelFormat::Fatbin
        );
        assert_eq!(
            detect_and_validate_kernel_module(&sample_cubin()).unwrap(),
            CustomKernelFormat::Cubin
        );
        assert_eq!(
            detect_and_validate_kernel_module(&sample_metallib()).unwrap(),
            CustomKernelFormat::Metallib
        );
        assert_eq!(
            detect_and_validate_kernel_module(&sample_ptx()).unwrap(),
            CustomKernelFormat::Ptx
        );
        let mut nul_ptx = sample_ptx();
        nul_ptx.push(0);
        assert_eq!(
            detect_and_validate_kernel_module(&nul_ptx).unwrap(),
            CustomKernelFormat::Ptx
        );
    }

    #[test]
    fn rejects_invalid_truncated_and_oversized_kernel_modules() {
        assert!(detect_and_validate_kernel_module(&[]).is_err());
        assert!(detect_and_validate_kernel_module(b"abc").is_err());
        assert!(detect_and_validate_kernel_module(b"not a gpu module").is_err());
        // Truncated magic headers
        assert!(detect_and_validate_kernel_module(&FATBIN_MAGIC).is_err());
        assert!(detect_and_validate_kernel_module(&ELF_CUBIN_MAGIC).is_err());
        assert!(detect_and_validate_kernel_module(&METALLIB_MAGIC).is_err());
        // Bogus fatbin header_size > len and fat_size overflowing payload bounds
        let mut bad_fatbin = sample_fatbin();
        bad_fatbin[6..8].copy_from_slice(&512u16.to_le_bytes());
        assert!(detect_and_validate_kernel_module(&bad_fatbin).is_err());
        let mut bad_fat_size = sample_fatbin();
        bad_fat_size[8..16].copy_from_slice(&9999u64.to_le_bytes());
        assert!(detect_and_validate_kernel_module(&bad_fat_size).is_err());
        // Bogus ELF .cubin: wrong e_machine, out-of-bounds section/program tables
        let mut non_cuda_elf = sample_cubin();
        non_cuda_elf[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
        assert!(detect_and_validate_kernel_module(&non_cuda_elf).is_err());
        let mut oob_sh_elf = sample_cubin();
        oob_sh_elf[60..62].copy_from_slice(&99u16.to_le_bytes()); // e_shnum * 64 > len
        assert!(detect_and_validate_kernel_module(&oob_sh_elf).is_err());
        let mut oob_ph_elf = sample_cubin();
        oob_ph_elf[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
        oob_ph_elf[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
        oob_ph_elf[56..58].copy_from_slice(&10u16.to_le_bytes()); // e_phnum -> OOB
        assert!(detect_and_validate_kernel_module(&oob_ph_elf).is_err());
        // Bogus .metallib: truncated or file_size > len
        let mut bad_metallib = sample_metallib();
        bad_metallib[16..24].copy_from_slice(&4096u64.to_le_bytes());
        assert!(detect_and_validate_kernel_module(&bad_metallib).is_err());
        assert!(detect_and_validate_kernel_module(&sample_metallib()[..32]).is_err());
        // PTX missing `.target`
        assert!(detect_and_validate_kernel_module(b".version 8.5\nret;\n").is_err());
        // PTX with interior NUL byte
        assert!(detect_and_validate_kernel_module(b".version 8.5\0\n.target sm_89\n").is_err());
        // Oversized payload > 64 MiB
        let mut huge = vec![0u8; MAX_CUSTOM_KERNEL_MODULE_BYTES + 1];
        let huge_len = huge.len() as u64;
        huge[0..4].copy_from_slice(&METALLIB_MAGIC);
        huge[16..24].copy_from_slice(&huge_len.to_le_bytes());
        let err = detect_and_validate_kernel_module(&huge).unwrap_err();
        assert!(err.to_string().contains("exceeds"));
    }

    #[test]
    fn validates_kernel_names_and_launch_config() {
        assert!(validate_kernel_name("fused_rope_fwd").is_ok());
        assert!(validate_kernel_name("_Z10my_kernelPfS_i").is_ok());
        assert!(validate_kernel_name("").is_err());
        assert!(validate_kernel_name("bad name").is_err());
        assert!(validate_kernel_name("bad\0name").is_err());
        assert!(validate_kernel_name("../escape").is_err());
        assert!(validate_kernel_name(&"a".repeat(MAX_CUSTOM_KERNEL_NAME_BYTES + 1)).is_err());

        let cfg = LaunchConfig::linear_1d(1000, 256, 4096).unwrap();
        assert_eq!(cfg.grid, [4, 1, 1]);
        assert_eq!(cfg.block, [256, 1, 1]);
        assert_eq!(cfg.shared_mem_bytes, 4096);
        assert!(LaunchConfig::new([0, 1, 1], [128, 1, 1], 0).is_err());
        assert!(LaunchConfig::new([1, 1, 1], [32, 32, 2], 0).is_err());
        assert!(LaunchConfig::linear_1d(0, 128, 0).is_err());
    }

    #[test]
    fn cpu_engine_load_validates_format_then_returns_unsupported() {
        let engine = Engine::cpu(SmArch::Sm89);
        // Invalid bytes fail with Error::Config before backend check.
        let bad = engine.load_custom_kernel_module(b"garbage");
        assert!(matches!(bad, Err(Error::Config(_))));
        // Valid fatbin / metallib fail cleanly with Error::Unsupported on CPU backend.
        let fatbin = engine.load_custom_kernel_module(&sample_fatbin());
        assert!(matches!(fatbin, Err(Error::Unsupported(_))));
        let metallib = engine.load_custom_kernel_module(&sample_metallib());
        assert!(matches!(metallib, Err(Error::Unsupported(_))));
    }

    #[test]
    fn validates_kernel_args_ownership_mutability_and_liveness() {
        let engine_a = Engine::cpu(SmArch::Sm89);
        let engine_b = Engine::cpu(SmArch::Sm89);
        let ctx_a = StepCtx::with_engine(Arc::clone(&engine_a), 64 * 1024).unwrap();
        let ctx_b = StepCtx::with_engine(Arc::clone(&engine_b), 64 * 1024).unwrap();

        let persistent_a = ctx_a.alloc_persistent([4, 4], DType::F32).unwrap();
        let scratch_a = ctx_a.alloc([4, 4], DType::F32).unwrap();
        let scratch_b = ctx_b.alloc([4, 4], DType::F32).unwrap();

        // Owned tensors + scalars pass validation on engine_a.
        validate_kernel_args(
            &engine_a,
            &[
                KernelArg::Tensor(scratch_a.clone()),
                KernelArg::TensorMut(persistent_a.clone()),
                KernelArg::I32(16),
                KernelArg::F32(1.0),
            ],
        )
        .unwrap();

        // Cross-engine scratch tensor from engine_b MUST be rejected on engine_a!
        assert!(validate_kernel_args(&engine_a, &[KernelArg::Tensor(scratch_b)]).is_err());

        // Host-only tensor MUST be rejected!
        let host = Tensor::from_host_f32(&[1.0; 4], [4]).unwrap();
        assert!(validate_kernel_args(&engine_a, &[KernelArg::Tensor(host.clone())]).is_err());
        assert!(validate_kernel_args(&engine_a, &[KernelArg::TensorMut(host)]).is_err());

        // Immutable Weight tensor passes read-only `KernelArg::Tensor`, rejected for `TensorMut`!
        let weight = Tensor::from_weight(
            WeightSlice {
                group: "g0".into(),
                key: "w0".into(),
                byte_offset: 0,
                byte_len: 16,
            },
            [4],
            DType::F32,
        )
        .unwrap();
        assert!(validate_kernel_args(&engine_a, &[KernelArg::Tensor(weight.clone())]).is_ok());
        assert!(validate_kernel_args(&engine_a, &[KernelArg::TensorMut(weight)]).is_err());

        // Synthetic unbacked PersistentHandle MUST be rejected!
        let fake_handle = Arc::new(PersistentHandle::new(999, 16, Some("fake".into())));
        let fake_tensor =
            Tensor::from_persistent(fake_handle, DimVec::from_slice(&[4]).unwrap(), DType::F32)
                .unwrap();
        assert!(validate_kernel_args(&engine_a, &[KernelArg::Tensor(fake_tensor)]).is_err());

        // Escaped scratch tensor from closed scope MUST be rejected!
        let escaped = ctx_a.scope(|inner| inner.alloc([4], DType::F32)).unwrap();
        assert!(validate_kernel_args(&engine_a, &[KernelArg::Tensor(escaped)]).is_err());

        // Too many arguments MUST be rejected!
        let too_many: Vec<KernelArg> = (0..=MAX_CUSTOM_KERNEL_ARGS)
            .map(|i| KernelArg::U32(i as u32))
            .collect();
        assert!(validate_kernel_args(&engine_a, &too_many).is_err());
    }
}
