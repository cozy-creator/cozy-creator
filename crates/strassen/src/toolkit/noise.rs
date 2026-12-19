//! Deterministic PRNGs matching PyTorch CPU (`MT19937` + ATen Box-Muller), Philox4x32-10,
//! explicit legacy SplitMix64 (`DeterministicNormalRng`), and legacy xorshift64*
//! (`strassen::toolkit::noise`).
//!
//! Strictly `#![forbid(unsafe_code)]`, zero global mutable RNG state, and zero hardcoded model
//! names.

#![forbid(unsafe_code)]

use crate::v1::ctx::StepCtx;
use crate::v1::tensor::{DType, IntoShape, Tensor};
use crate::{Error, Result};

const MT_N: usize = 624;
const MT_M: usize = 397;
const MT_MATRIX_A: u32 = 0x9908_b0df;
const MT_UMASK: u32 = 0x8000_0000;
const MT_LMASK: u32 = 0x7fff_ffff;

/// Exact clone of PyTorch ATen's `at::mt19937_engine` (`ATen/core/MT19937RNGEngine.h`) plus
/// `at::CPUGeneratorImpl`'s cached normal samples (`ATen/CPUGeneratorImpl.cpp`).
#[derive(Debug, Clone)]
pub struct TorchCpuRng {
    seed: u64,
    state: [u32; MT_N],
    left: i32,
    next: usize,
    next_double_normal: Option<f64>,
}

impl TorchCpuRng {
    /// Construct a fresh generator matching `torch.Generator("cpu").manual_seed(seed)`.
    pub fn manual_seed(seed: u64) -> Self {
        let mut state = [0u32; MT_N];
        state[0] = (seed & 0xffff_ffff) as u32;
        for j in 1..MT_N {
            let prev = state[j - 1];
            state[j] = 1_812_433_253u32
                .wrapping_mul(prev ^ (prev >> 30))
                .wrapping_add(j as u32);
        }
        Self {
            seed,
            state,
            left: 1,
            next: 0,
            next_double_normal: None,
        }
    }

    /// Initial seed passed to [`Self::manual_seed`].
    #[inline]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    #[inline]
    fn twist(u: u32, v: u32) -> u32 {
        let mixed = (u & MT_UMASK) | (v & MT_LMASK);
        (mixed >> 1) ^ if (v & 1) != 0 { MT_MATRIX_A } else { 0 }
    }

    fn next_state(&mut self) {
        self.left = MT_N as i32;
        self.next = 0;

        for i in 0..(MT_N - MT_M) {
            self.state[i] = self.state[i + MT_M] ^ Self::twist(self.state[i], self.state[i + 1]);
        }
        for i in (MT_N - MT_M)..(MT_N - 1) {
            self.state[i] =
                self.state[i + MT_M - MT_N] ^ Self::twist(self.state[i], self.state[i + 1]);
        }
        self.state[MT_N - 1] =
            self.state[MT_M - 1] ^ Self::twist(self.state[MT_N - 1], self.state[0]);
    }

    /// Generate the next 32-bit MT19937 output (`at::CPUGeneratorImpl::random()`).
    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        self.left -= 1;
        if self.left == 0 {
            self.next_state();
        }
        let mut y = self.state[self.next];
        self.next += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }

    /// Generate the next 64-bit output (`at::CPUGeneratorImpl::random64()`: `(r1 << 32) | r2`).
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let r1 = self.next_u32();
        let r2 = self.next_u32();
        (u64::from(r1) << 32) | u64::from(r2)
    }

    /// Exact `at::uniform_real_distribution<float>(0, 1)` (`(r & ((1<<24)-1)) * 2^-24`).
    #[inline]
    pub fn uniform_f32(&mut self) -> f32 {
        const MASK: u32 = (1u32 << 24) - 1;
        const DIVISOR: f32 = 1.0_f32 / ((1u32 << 24) as f32);
        ((self.next_u32() & MASK) as f32) * DIVISOR
    }

    /// Exact `at::uniform_real_distribution<double>(0, 1)` (`(r64 & ((1<<53)-1)) * 2^-53`).
    #[inline]
    pub fn uniform_f64(&mut self) -> f64 {
        const MASK: u64 = (1u64 << 53) - 1;
        const DIVISOR: f64 = 1.0_f64 / ((1u64 << 53) as f64);
        ((self.next_u64() & MASK) as f64) * DIVISOR
    }

    /// Draw one `N(0, 1)` double sample via `at::normal_distribution<double>(0, 1)` with
    /// ATen's `next_double_normal_sample_` cache.
    fn next_normal_f64_scalar(&mut self) -> f64 {
        if let Some(cached) = self.next_double_normal.take() {
            return cached;
        }
        let u1 = self.uniform_f64();
        let u2 = self.uniform_f64();
        let r = (-2.0_f64 * (-u2).ln_1p()).sqrt();
        let theta = 2.0_f64 * std::f64::consts::PI * u1;
        self.next_double_normal = Some(r * theta.sin());
        r * theta.cos()
    }

    #[inline]
    fn normal_fill_16_f32(buf: &mut [f32]) {
        debug_assert!(buf.len() >= 16);
        for j in 0..8 {
            let u1 = 1.0_f32 - buf[j];
            let u2 = buf[j + 8];
            let radius = (-2.0_f32 * u1.ln()).sqrt();
            // Matches ATen scalar `const float theta = 2.0f * c10::pi<double> * u2;`
            let theta = (2.0_f64 * std::f64::consts::PI * f64::from(u2)) as f32;
            buf[j] = radius * theta.cos();
            buf[j + 8] = radius * theta.sin();
        }
    }

    #[inline]
    fn normal_fill_16_f64(buf: &mut [f64]) {
        debug_assert!(buf.len() >= 16);
        for j in 0..8 {
            let u1 = 1.0_f64 - buf[j];
            let u2 = buf[j + 8];
            let radius = (-2.0_f64 * u1.ln()).sqrt();
            let theta = 2.0_f64 * std::f64::consts::PI * u2;
            buf[j] = radius * theta.cos();
            buf[j + 8] = radius * theta.sin();
        }
    }

    /// Generate `count` standard-normal `f32` samples matching `torch.randn(count, generator=g)`
    /// on CPU (`ATen/native/cpu/DistributionTemplates.h::normal_kernel`).
    pub fn randn_f32(&mut self, count: usize) -> Vec<f32> {
        if count == 0 {
            return Vec::new();
        }
        if count < 16 {
            let mut out = Vec::with_capacity(count);
            for _ in 0..count {
                out.push(self.next_normal_f64_scalar() as f32);
            }
            return out;
        }

        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            out.push(self.uniform_f32());
        }
        let mut i = 0usize;
        while i + 16 <= count {
            Self::normal_fill_16_f32(&mut out[i..i + 16]);
            i += 16;
        }
        if !count.is_multiple_of(16) {
            let off = count - 16;
            for slot in &mut out[off..count] {
                *slot = self.uniform_f32();
            }
            Self::normal_fill_16_f32(&mut out[off..count]);
        }
        out
    }

    /// Generate `count` standard-normal `f64` samples matching
    /// `torch.randn(count, dtype=torch.float64, generator=g)` on CPU.
    pub fn randn_f64(&mut self, count: usize) -> Vec<f64> {
        if count == 0 {
            return Vec::new();
        }
        if count < 16 {
            let mut out = Vec::with_capacity(count);
            for _ in 0..count {
                out.push(self.next_normal_f64_scalar());
            }
            return out;
        }

        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            out.push(self.uniform_f64());
        }
        let mut i = 0usize;
        while i + 16 <= count {
            Self::normal_fill_16_f64(&mut out[i..i + 16]);
            i += 16;
        }
        if !count.is_multiple_of(16) {
            let off = count - 16;
            for slot in &mut out[off..count] {
                *slot = self.uniform_f64();
            }
            Self::normal_fill_16_f64(&mut out[off..count]);
        }
        out
    }
}

/// Counter-based Philox4x32-10 PRNG + Box-Muller Gaussian sampler (CUDA-style counter RNG).
#[derive(Debug, Clone)]
pub struct Philox4x32Rng {
    seed: u64,
    counter: u64,
    subsequence: u64,
}

impl Philox4x32Rng {
    const M0: u32 = 0xD251_1F53;
    const M1: u32 = 0xCD9E_8D57;
    const W0: u32 = 0x9E37_79B9;
    const W1: u32 = 0xBB67_AE85;

    pub const fn new(seed: u64) -> Self {
        Self {
            seed,
            counter: 0,
            subsequence: 0,
        }
    }

    pub const fn with_subsequence(seed: u64, subsequence: u64) -> Self {
        Self {
            seed,
            counter: 0,
            subsequence,
        }
    }

    #[inline]
    fn round(ctr: [u32; 4], key: [u32; 2]) -> [u32; 4] {
        let p0 = u64::from(Self::M0) * u64::from(ctr[0]);
        let p1 = u64::from(Self::M1) * u64::from(ctr[2]);
        let lo0 = p0 as u32;
        let hi0 = (p0 >> 32) as u32;
        let lo1 = p1 as u32;
        let hi1 = (p1 >> 32) as u32;
        [hi1 ^ ctr[1] ^ key[0], lo1, hi0 ^ ctr[3] ^ key[1], lo0]
    }

    /// Evaluate 10 rounds of Philox4x32 at `(counter, subsequence)`.
    pub fn next_block_u32(&mut self) -> [u32; 4] {
        let mut ctr = [
            (self.counter & 0xffff_ffff) as u32,
            (self.counter >> 32) as u32,
            (self.subsequence & 0xffff_ffff) as u32,
            (self.subsequence >> 32) as u32,
        ];
        let mut key = [(self.seed & 0xffff_ffff) as u32, (self.seed >> 32) as u32];
        for _ in 0..10 {
            ctr = Self::round(ctr, key);
            key[0] = key[0].wrapping_add(Self::W0);
            key[1] = key[1].wrapping_add(Self::W1);
        }
        self.counter = self.counter.wrapping_add(1);
        ctr
    }

    /// Generate `count` i.i.d. `N(0, 1)` FP32 samples via Philox4x32-10 + Box-Muller.
    pub fn randn_f32(&mut self, count: usize) -> Vec<f32> {
        // Maps uint32 to (0, 1] matching curand_uniform (`(x + 0.5) * 2^-32`).
        const INV_2_32: f64 = 1.0_f64 / 4_294_967_296.0_f64;
        let mut out = Vec::with_capacity(count);
        while out.len() < count {
            let block = self.next_block_u32();
            for pair in 0..2 {
                let u1 = (f64::from(block[pair * 2]) + 0.5) * INV_2_32;
                let u2 = (f64::from(block[pair * 2 + 1]) + 0.5) * INV_2_32;
                let r = (-2.0_f64 * u1.ln()).sqrt();
                let theta = std::f64::consts::TAU * u2;
                if out.len() < count {
                    out.push((r * theta.cos()) as f32);
                }
                if out.len() < count {
                    out.push((r * theta.sin()) as f32);
                }
            }
        }
        out
    }
}

/// Explicit SplitMix64 + Box-Muller PRNG for legacy parity where required.
#[derive(Debug, Clone)]
pub struct SplitMix64Rng {
    state: u64,
    spare: Option<f64>,
}

impl SplitMix64Rng {
    const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

    pub const fn new(seed: u64) -> Self {
        Self {
            state: seed,
            spare: None,
        }
    }

    #[inline]
    pub fn mix(mut z: u64) -> u64 {
        z = z.wrapping_add(Self::GAMMA);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let out = Self::mix(self.state);
        self.state = self.state.wrapping_add(Self::GAMMA);
        out
    }

    #[inline]
    fn next_open_unit(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) * (1.0_f64 / ((1u64 << 53) as f64))
    }

    pub fn randn_f32(&mut self, count: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(count);
        while out.len() < count {
            if let Some(s) = self.spare.take() {
                out.push(s as f32);
                continue;
            }
            let u1 = self.next_open_unit();
            let u2 = self.next_open_unit();
            let r = (-2.0_f64 * u1.ln()).sqrt();
            let theta = std::f64::consts::TAU * u2;
            out.push((r * theta.cos()) as f32);
            if out.len() < count {
                out.push((r * theta.sin()) as f32);
            } else {
                self.spare = Some(r * theta.sin());
            }
        }
        out
    }
}

/// Legacy xorshift64* + Box-Muller PRNG reproducing Cozy 0.28 (`54bf79feb5`
/// `deterministic_gaussian_f32` / `flux2_app::deterministic_gaussian_bf16`) bit-for-bit.
#[derive(Debug, Clone)]
pub struct Xorshift64StarRng {
    state: u64,
    spare: Option<f64>,
}

impl Xorshift64StarRng {
    const GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;
    const ZERO_FALLBACK: u64 = 0x517c_c1b7_2722_0a95;
    const MULT: u64 = 0x2545_f491_4f6c_dd1d;

    pub const fn new(seed: u64) -> Self {
        let s = seed.wrapping_add(Self::GAMMA);
        let state = if s == 0 { Self::ZERO_FALLBACK } else { s };
        Self { state, spare: None }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state ^= self.state >> 12;
        self.state ^= self.state << 25;
        self.state ^= self.state >> 27;
        self.state.wrapping_mul(Self::MULT)
    }

    #[inline]
    fn next_open_unit(&mut self) -> f64 {
        let s = self.next_u64();
        (((s >> 11) as f64) + 0.5) / ((1u64 << 53) as f64)
    }

    #[inline]
    pub fn randn_f32(&mut self, count: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(count);
        while out.len() < count {
            if let Some(s) = self.spare.take() {
                out.push(s as f32);
                continue;
            }
            let (u1, u2) = (self.next_open_unit(), self.next_open_unit());
            let (r, theta) = ((-2.0_f64 * u1.ln()).sqrt(), std::f64::consts::TAU * u2);
            out.push((r * theta.cos()) as f32);
            if out.len() < count {
                out.push((r * theta.sin()) as f32);
            } else {
                self.spare = Some(r * theta.sin());
            }
        }
        out
    }
}

/// Legacy Cozy 0.28 (`54bf79feb5`) xorshift64* + Box-Muller standard-normal vector.
pub fn legacy_xorshift64star_gaussian_f32(seed: u64, count: usize) -> Vec<f32> {
    Xorshift64StarRng::new(seed).randn_f32(count)
}

/// Legacy Cozy 0.28 (`54bf79feb5` `DeterministicNormalRng`) SplitMix64 + Box-Muller vector.
pub fn legacy_deterministic_normal_f32(seed: u64, count: usize) -> Vec<f32> {
    SplitMix64Rng::new(seed).randn_f32(count)
}

#[derive(Debug, Clone)]
enum NoiseBackend {
    TorchCpu(TorchCpuRng),
    Philox(Philox4x32Rng),
    SplitMix64(SplitMix64Rng),
    Xorshift64Star(Xorshift64StarRng),
}

/// Unified, zero-global-state Strassen noise generator (`strassen::noise::Noise`).
#[derive(Debug, Clone)]
pub struct Noise {
    seed: u64,
    backend: NoiseBackend,
}

impl Noise {
    /// Construct an exact PyTorch CPU `torch.Generator("cpu").manual_seed(seed)` generator.
    pub fn torch_cpu(seed: u64) -> Self {
        Self {
            seed,
            backend: NoiseBackend::TorchCpu(TorchCpuRng::manual_seed(seed)),
        }
    }

    /// Construct a counter-based Philox4x32-10 generator seeded at `seed`.
    pub fn philox(seed: u64) -> Self {
        Self {
            seed,
            backend: NoiseBackend::Philox(Philox4x32Rng::new(seed)),
        }
    }

    /// Construct an explicit SplitMix64 + Box-Muller generator (`DeterministicNormalRng` parity).
    pub fn splitmix64(seed: u64) -> Self {
        Self {
            seed,
            backend: NoiseBackend::SplitMix64(SplitMix64Rng::new(seed)),
        }
    }

    /// Construct a legacy xorshift64* + Box-Muller generator (`54bf79feb5` saved-seed parity).
    pub fn xorshift64star(seed: u64) -> Self {
        Self {
            seed,
            backend: NoiseBackend::Xorshift64Star(Xorshift64StarRng::new(seed)),
        }
    }

    /// Seed that initialized this generator.
    #[inline]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// Derive a deterministic, domain-separated child generator for `(domain, step)` without
    /// mutating the parent stream.
    pub fn stream(&self, domain: &str, step: u64) -> Self {
        let mut h = SplitMix64Rng::mix(self.seed ^ step.rotate_left(17));
        for &b in domain.as_bytes() {
            h = SplitMix64Rng::mix(h ^ u64::from(b));
        }
        match &self.backend {
            NoiseBackend::TorchCpu(_) => Self::torch_cpu(h),
            NoiseBackend::Philox(_) => Self {
                seed: h,
                backend: NoiseBackend::Philox(Philox4x32Rng::with_subsequence(h, step)),
            },
            NoiseBackend::SplitMix64(_) => Self::splitmix64(h),
            NoiseBackend::Xorshift64Star(_) => Self::xorshift64star(h),
        }
    }

    /// Generate `count` standard-normal `N(0, 1)` FP32 values.
    pub fn randn_f32(&mut self, count: usize) -> Vec<f32> {
        match &mut self.backend {
            NoiseBackend::TorchCpu(rng) => rng.randn_f32(count),
            NoiseBackend::Philox(rng) => rng.randn_f32(count),
            NoiseBackend::SplitMix64(rng) => rng.randn_f32(count),
            NoiseBackend::Xorshift64Star(rng) => rng.randn_f32(count),
        }
    }

    /// Generate `count` standard-normal `N(0, 1)` FP64 values (exact PyTorch CPU `float64` path
    /// when backed by [`Self::torch_cpu`]).
    pub fn randn_f64(&mut self, count: usize) -> Vec<f64> {
        match &mut self.backend {
            NoiseBackend::TorchCpu(rng) => rng.randn_f64(count),
            _ => self.randn_f32(count).into_iter().map(f64::from).collect(),
        }
    }

    /// Materialize a standard-normal [`Tensor`] directly on `ctx` in `dtype` (`F32`, `Bf16`, or
    /// `Fp16`).
    pub fn randn_tensor(
        &mut self,
        ctx: &StepCtx,
        shape: impl IntoShape,
        dtype: DType,
    ) -> Result<Tensor> {
        let shape = shape.into_shape()?;
        let numel = shape.numel()?;
        let vals = self.randn_f32(numel);
        match dtype {
            DType::F32 => ctx.from_host_f32(&vals, shape),
            DType::Bf16 => ctx.from_host_f32_as_bf16(&vals, shape),
            DType::Fp16 => ctx.from_host_f32_as_fp16(&vals, shape),
            other => Err(Error::Unsupported(format!(
                "Noise::randn_tensor supports F32/Bf16/Fp16, got {other}"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn torch_cpu_manual_seed_0_matches_pytorch_golden_values() {
        // Exact golden values from PyTorch CPU `torch.Generator("cpu").manual_seed(0)` -> `torch.randn(5)`:
        // tensor([ 1.5410, -0.2934, -2.1788,  0.5684, -1.0845])
        // Exact IEEE-754 float32 bit representations from ATen normal_distribution<double>:
        let mut n = Noise::torch_cpu(0);
        let vals = n.randn_f32(5);
        assert_eq!(vals.len(), 5);
        let expected: [f32; 5] = [
            1.540_996_1,
            -0.293_428_9,
            -2.178_789_4,
            0.568_431_26,
            -1.084_522_4,
        ];
        for (i, (&got, &want)) in vals.iter().zip(expected.iter()).enumerate() {
            assert!(
                (got - want).abs() <= 1e-6,
                "seed=0 index {i}: got {got:.8} (0x{:08x}), want {want:.8} (0x{:08x})",
                got.to_bits(),
                want.to_bits()
            );
        }
        // Verify exact bit-for-bit IEEE-754 float32 parity with PyTorch CPU ATen `normal_distribution<double>`.
        assert_eq!(vals[0].to_bits(), 0x3fc5_3f5c);
        assert_eq!(vals[1].to_bits(), 0xbe96_3c50);
        assert_eq!(vals[2].to_bits(), 0xc00b_7149);
        assert_eq!(vals[3].to_bits(), 0x3f11_84b6);
        assert_eq!(vals[4].to_bits(), 0xbf8a_d1a1);
    }

    #[test]
    fn torch_cpu_manual_seed_42_matches_pytorch_golden_values() {
        // Exact golden values from PyTorch CPU `torch.Generator("cpu").manual_seed(42)` -> `torch.randn(5)`:
        // tensor([ 0.3367,  0.1288,  0.2345,  0.2303, -1.1229])
        let mut n = Noise::torch_cpu(42);
        let vals = n.randn_f32(5);
        let expected_bits: [u32; 5] = [
            0x3eac_62ae,
            0x3e03_e69d,
            0x3e70_16e7,
            0x3e6b_dc6c,
            0xbf8f_b9c2,
        ];
        for (i, (&got, &want_bits)) in vals.iter().zip(expected_bits.iter()).enumerate() {
            assert_eq!(
                got.to_bits(),
                want_bits,
                "seed=42 index {i}: got {got:.8} (0x{:08x}), want 0x{want_bits:08x}",
                got.to_bits()
            );
        }
    }

    #[test]
    fn torch_cpu_normal_fill_16_and_non_multiple_tail_are_deterministic_and_normal() {
        let mut n1 = Noise::torch_cpu(42);
        let mut n2 = Noise::torch_cpu(42);
        let a = n1.randn_f32(20);
        let b = n2.randn_f32(20);
        assert_eq!(a, b);
        assert!(a.iter().all(|v| v.is_finite()));

        // Verify statistical moments over 16,384 samples (`normal_fill_16` path).
        let mut big = Noise::torch_cpu(0);
        let samples = big.randn_f32(16_384);
        let mean: f64 = samples.iter().map(|&v| f64::from(v)).sum::<f64>() / (samples.len() as f64);
        let var: f64 = samples
            .iter()
            .map(|&v| {
                let d = f64::from(v) - mean;
                d * d
            })
            .sum::<f64>()
            / (samples.len() as f64);
        assert!(mean.abs() < 0.03, "mean out of range: {mean}");
        assert!((var - 1.0).abs() < 0.05, "variance out of range: {var}");
    }

    #[test]
    fn philox_splitmix_and_child_streams_are_deterministic_and_distinct() {
        let p1 = Noise::philox(123).randn_f32(64);
        let p2 = Noise::philox(123).randn_f32(64);
        assert_eq!(p1, p2);
        assert_ne!(p1, Noise::philox(124).randn_f32(64));

        let s1 = Noise::splitmix64(123).randn_f32(64);
        let s2 = Noise::splitmix64(123).randn_f32(64);
        assert_eq!(s1, s2);
        assert_ne!(s1, p1);

        let parent = Noise::torch_cpu(99);
        let c_a = parent.stream("latent", 0).randn_f32(16);
        let c_b = parent.stream("latent", 1).randn_f32(16);
        let c_c = parent.stream("ancestral", 0).randn_f32(16);
        assert_ne!(c_a, c_b);
        assert_ne!(c_a, c_c);
        assert_eq!(c_a, parent.stream("latent", 0).randn_f32(16));
    }

    #[test]
    fn randn_tensor_materializes_f32_and_bf16_on_step_ctx() {
        let ctx = StepCtx::new(1024 * 1024);
        let mut n = Noise::torch_cpu(42);
        let t_f32 = n.randn_tensor(&ctx, [2, 8], DType::F32).unwrap();
        assert_eq!(t_f32.shape(), &[2, 8]);
        assert_eq!(t_f32.dtype(), DType::F32);
        let host = ctx.to_host_f32(&t_f32).unwrap();
        assert_eq!(host, Noise::torch_cpu(42).randn_f32(16));

        let mut n_bf16 = Noise::torch_cpu(42);
        let t_bf16 = n_bf16.randn_tensor(&ctx, [2, 8], DType::Bf16).unwrap();
        assert_eq!(t_bf16.dtype(), DType::Bf16);
    }

    #[test]
    fn legacy_rngs_match_54bf79feb5_vectors_bit_for_bit() {
        let box_muller = |count: usize, mut u01: Box<dyn FnMut() -> f64>| -> Vec<u32> {
            let mut out = Vec::with_capacity(count);
            while out.len() < count {
                let (r, th) = ((-2.0 * u01().ln()).sqrt(), std::f64::consts::TAU * u01());
                out.push(((r * th.cos()) as f32).to_bits());
                if out.len() < count {
                    out.push(((r * th.sin()) as f32).to_bits());
                }
            }
            out
        };
        let seeds = [
            0u64, 42, 42 ^ 0x464c_5558_3200_0001, 42 ^ 0x464c_5558_3300_0001,
            42 ^ 0x5157_454e_3200_0001, 42 ^ 0x4b52_4541_3200_0001,
            0u64.wrapping_sub(0x9e37_79b9_7f4a_7c15),
        ];
        let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        for seed in seeds {
            for count in [1usize, 7, 16, 65] {
                let mut xs = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
                if xs == 0 {
                    xs = 0x517c_c1b7_2722_0a95;
                }
                let want_x = box_muller(count, Box::new(move || {
                    xs ^= xs >> 12; xs ^= xs << 25; xs ^= xs >> 27;
                    (((xs.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) as f64) + 0.5) / ((1u64 << 53) as f64)
                }));
                assert_eq!(bits(Noise::xorshift64star(seed).randn_f32(count)), want_x);
                assert_eq!(bits(legacy_xorshift64star_gaussian_f32(seed, count)), want_x);

                let mut sm = seed;
                let want_s = box_muller(count, Box::new(move || {
                    let mut z = sm.wrapping_add(0x9E37_79B9_7F4A_7C15);
                    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                    sm = sm.wrapping_add(0x9E37_79B9_7F4A_7C15);
                    ((((z ^ (z >> 31)) >> 11) as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
                }));
                assert_eq!(bits(Noise::splitmix64(seed).randn_f32(count)), want_s);
                assert_eq!(bits(legacy_deterministic_normal_f32(seed, count)), want_s);
            }
        }
    }
}
