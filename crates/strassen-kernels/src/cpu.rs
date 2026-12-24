//! Gated MLPs computed by the processor where their weights lie in RAM, by upstream's own ggml-cpu (`csrc/cpu`).

#![allow(unsafe_code)]

use std::ffi::{c_char, c_void};
use std::path::Path;
use std::ptr::NonNull;
use std::sync::Arc;

use crate::abi::{OpenSidecarLib, dlopen_open_sidecar, open_and_hash_sidecar};
use crate::{Error, Result, pins};

/// The library's `sm` in `KERNEL_PINS`.
pub const CPU_PIN_SM: &str = "cpu-avx2";

const ABI_VERSION: u32 = 1;

#[repr(C)]
struct RawMatrix {
    data: *const c_void,
    bytes: u64,
    ggml_type: i32,
}

#[repr(C)]
struct RawGatedMlp {
    gate: RawMatrix,
    up: RawMatrix,
    down: RawMatrix,
    dim: i64,
    hidden: i64,
    rows: i64,
    x: *const f32,
    out: *mut f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RawKernels {
    abi_version: u32,
    struct_size: u32,
    pool_new: unsafe extern "C" fn(i32, *const i32) -> *mut c_void,
    pool_free: unsafe extern "C" fn(*mut c_void),
    pool_pause: unsafe extern "C" fn(*mut c_void),
    gated_mlps: unsafe extern "C" fn(*mut c_void, *const RawGatedMlp, u64, *mut c_char, u64) -> i32,
}

/// A matrix in GGML's own layout, one row per output.
#[derive(Clone, Copy)]
pub struct Matrix<'a> {
    pub bytes: &'a [u8],
    pub ggml_type: i32,
}

/// `out = down(silu(gate(x)) * up(x))`, `dim` numbers a row. An expert is one of these too.
pub struct GatedMlp<'a> {
    pub gate: Matrix<'a>,
    pub up: Matrix<'a>,
    pub down: Matrix<'a>,
    pub dim: usize,
    pub hidden: usize,
    pub x: &'a [f32],
    pub out: &'a mut [f32],
}

pub struct CpuKernels {
    raw: RawKernels,
    _lib: OpenSidecarLib,
}

impl CpuKernels {
    /// `None` if this processor can't run them.
    pub fn load(path: &Path) -> Result<Option<Arc<Self>>> {
        if !runs_here() {
            tracing::info!("this processor has no AVX2: weights that don't fit on the card are copied to it, never computed here");
            return Ok(None);
        }
        let refused = |why: String| Error::Kernel(format!("processor kernels {}: {why}", path.display()));
        let (file, sha256) = open_and_hash_sidecar(path)?;
        if !pins::allow_unpinned_kernels_active() {
            match pins::expected_sha256(pins::CURRENT_TARGET, CPU_PIN_SM) {
                Some(pin) if !pin.eq_ignore_ascii_case(&sha256) => {
                    return Err(refused(format!("their digest is {sha256}, not {pin}")));
                }
                None if pins::strict_kernel_pins_enabled() => return Err(refused("they have no pin".to_owned())),
                _ => {}
            }
        }
        let lib = dlopen_open_sidecar(file, path)?;
        // SAFETY: `strassen_cpu_kernels` has this signature in every version (`csrc/cpu/strassen_kernels_cpu.h`), and
        // returns a static table that starts with its version and size. The rest is read once both match.
        let raw = unsafe {
            let table = lib
                .lib
                .get::<unsafe extern "C" fn() -> *const RawKernels>(b"strassen_cpu_kernels\0")
                .map_err(|e| refused(e.to_string()))?();
            let (version, size) = (*table.cast::<u32>(), *table.cast::<u32>().add(1));
            if (version, size as usize) != (ABI_VERSION, size_of::<RawKernels>()) {
                return Err(refused(format!("version {version} of {size} bytes, expected {ABI_VERSION}")));
            }
            *table
        };
        Ok(Some(Arc::new(Self { raw, _lib: lib })))
    }

    /// Threads for [`CpuPool::gated_mlps`], its caller among them. `cpus` names a processor for each.
    pub fn pool(self: &Arc<Self>, threads: usize, cpus: Option<&[i32]>) -> Result<CpuPool> {
        if cpus.is_some_and(|c| c.len() != threads) {
            return Err(Error::Config(format!("{threads} threads need as many processors")));
        }
        let count = i32::try_from(threads).unwrap_or(0);
        // SAFETY: `cpus` is null or holds `threads` numbers, which is checked above.
        let raw = unsafe { (self.raw.pool_new)(count, cpus.map_or(std::ptr::null(), <[i32]>::as_ptr)) };
        let raw = NonNull::new(raw).ok_or_else(|| Error::Kernel(format!("no pool of {threads} threads")))?;
        Ok(CpuPool { raw, kernels: Arc::clone(self) })
    }
}

fn runs_here() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        // What `csrc/cpu/CMakeLists.txt` turns on.
        is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("bmi2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

pub struct CpuPool {
    raw: NonNull<c_void>,
    kernels: Arc<CpuKernels>,
}

// SAFETY: the pool isn't tied to the thread that made it, and every use takes `&mut self`.
unsafe impl Send for CpuPool {}

impl CpuPool {
    pub fn gated_mlps(&mut self, mlps: &mut [GatedMlp<'_>]) -> Result<()> {
        let mut raw = Vec::with_capacity(mlps.len());
        for mlp in mlps {
            let rows = mlp.x.len() / mlp.dim.max(1);
            if mlp.x.len() != rows * mlp.dim || mlp.out.len() != mlp.x.len() {
                let (x, out) = (mlp.x.len(), mlp.out.len());
                return Err(Error::Config(format!("{x} numbers in and {out} out aren't rows of {}", mlp.dim)));
            }
            let matrix = |m: Matrix<'_>| RawMatrix {
                data: m.bytes.as_ptr().cast(),
                bytes: m.bytes.len() as u64,
                ggml_type: m.ggml_type,
            };
            raw.push(RawGatedMlp {
                gate: matrix(mlp.gate),
                up: matrix(mlp.up),
                down: matrix(mlp.down),
                dim: mlp.dim as i64,
                hidden: mlp.hidden as i64,
                rows: rows as i64,
                x: mlp.x.as_ptr(),
                out: mlp.out.as_mut_ptr(),
            });
        }
        let mut why = [0u8; 256];
        // SAFETY: the pool is alive, every pointer comes from a slice borrowed for the call, and the library checks the
        // matrices' lengths against their types and sizes before it reads them. The slices' lengths are checked above.
        let code = unsafe {
            let (len, why) = (why.len() as u64, why.as_mut_ptr().cast());
            (self.kernels.raw.gated_mlps)(self.raw.as_ptr(), raw.as_ptr(), raw.len() as u64, why, len)
        };
        if code == 0 {
            return Ok(());
        }
        let len = why.iter().position(|&b| b == 0).unwrap_or(why.len());
        Err(Error::Kernel(format!("processor kernels: {}", String::from_utf8_lossy(&why[..len]))))
    }

    /// Lets the threads sleep until the next call. Before that they spin for a while, since waking up takes longer.
    pub fn pause(&mut self) {
        // SAFETY: the pool is alive.
        unsafe { (self.kernels.raw.pool_pause)(self.raw.as_ptr()) }
    }
}

impl Drop for CpuPool {
    fn drop(&mut self) {
        // SAFETY: the pool is alive and never used again.
        unsafe { (self.kernels.raw.pool_free)(self.raw.as_ptr()) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "needs the library in build/cpu (csrc/cpu/CMakeLists.txt)"]
    fn the_built_library_computes_and_refuses() {
        let name = if cfg!(windows) { "strassen_kernels_cpu.dll" } else { "libstrassen_kernels_cpu.so" };
        let kernels = CpuKernels::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("build/cpu").join(name)).unwrap();
        let mut pool = kernels.expect("a processor with AVX2").pool(2, None).unwrap();

        let (dim, hidden) = (64, 96);
        let numbers = |count: usize, step: f32| (0..count).map(|i| (i as f32 * step).sin()).collect::<Vec<f32>>();
        let (gate, up, down) = (numbers(dim * hidden, 0.7), numbers(dim * hidden, 1.1), numbers(dim * hidden, 1.3));
        let bytes = |w: &[f32]| w.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
        let packed = [&gate, &up, &down].map(|w| bytes(w));
        let [g, u, d] = packed.each_ref().map(|w| Matrix { bytes: w, ggml_type: 0 });
        let x = numbers(3 * dim, 0.3);
        let mut out = vec![f32::NAN; x.len()];
        pool.gated_mlps(&mut [GatedMlp { gate: g, up: u, down: d, dim, hidden, x: &x, out: &mut out }]).unwrap();
        pool.pause();

        let times = |w: &[f32], x: &[f64]| -> Vec<f64> {
            w.chunks(x.len()).map(|row| row.iter().zip(x).map(|(w, x)| f64::from(*w) * x).sum()).collect()
        };
        for (x, out) in x.chunks(dim).zip(out.chunks(dim)) {
            let x: Vec<f64> = x.iter().map(|v| f64::from(*v)).collect();
            let gated: Vec<f64> = times(&gate, &x).iter().zip(times(&up, &x)).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
            let exact = times(&down, &gated);
            let most = exact.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            for (ours, exact) in out.iter().zip(&exact) {
                assert!((f64::from(*ours) - exact).abs() < 1e-4 * most, "{ours} instead of {exact}");
            }
        }

        let short = Matrix { bytes: &packed[2][4..], ggml_type: 0 };
        let refused = pool.gated_mlps(&mut [GatedMlp { gate: g, up: u, down: short, dim, hidden, x: &x, out: &mut out }]);
        assert!(refused.unwrap_err().to_string().contains("down has the wrong size"));
    }
}
