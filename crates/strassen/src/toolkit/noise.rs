//! Strassen's one noise generator (`strassen::toolkit::noise`): a port of PyTorch's CPU generator
//! (`MT19937` + ATen Box-Muller). Bit-for-bit parity is tested only on `torch.randn(5)` at seeds
//! 0 and 42, which use the scalar path; the 16-wide block and tail paths for 16 or more values are
//! tested for determinism and moments, not against PyTorch output.
//!
//! Strictly `#![forbid(unsafe_code)]`, zero global mutable RNG state, and zero hardcoded model
//! names.

#![forbid(unsafe_code)]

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

/// Strassen's noise generator (`strassen::noise::Noise`), a port of PyTorch's CPU generator.
#[derive(Debug, Clone)]
pub struct Noise(TorchCpuRng);

impl Noise {
    /// Construct the port of `torch.Generator("cpu").manual_seed(seed)`.
    pub fn torch_cpu(seed: u64) -> Self {
        Self(TorchCpuRng::manual_seed(seed))
    }

    /// Seed that initialized this generator.
    #[inline]
    pub const fn seed(&self) -> u64 {
        self.0.seed()
    }

    /// Generate `count` standard-normal `N(0, 1)` FP32 values.
    pub fn randn_f32(&mut self, count: usize) -> Vec<f32> {
        self.0.randn_f32(count)
    }

    /// Generate `count` standard-normal `N(0, 1)` FP64 values (PyTorch CPU `float64` path).
    pub fn randn_f64(&mut self, count: usize) -> Vec<f64> {
        self.0.randn_f64(count)
    }
}

/// Stateless SplitMix64 mixing step (`x -> splitmix64(x)`).
#[inline]
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Deterministic zero-dependency standard-normal `N(0, 1)` PRNG driven by SplitMix64 + Box-Muller.
#[derive(Debug, Clone)]
pub struct DeterministicNormalRng {
    state: u64,
    spare: Option<f64>,
}

impl DeterministicNormalRng {
    /// Create a deterministic Gaussian RNG initialized directly at `seed`.
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed,
            spare: None,
        }
    }

    /// Create a deterministic Gaussian RNG pre-offset by the golden-ratio constant
    /// (`seed.wrapping_add(0x9E37_79B9_7F4A_7C15)`).
    pub fn with_offset_seed(seed: u64) -> Self {
        Self::new(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    /// Advance SplitMix64 state and return the next pseudo-random `u64`.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let z = splitmix64(self.state);
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z
    }

    /// Draw a 53-bit uniform `f64` strictly inside `(0, 1)`, safe for `ln()`.
    #[inline]
    pub fn next_open_unit(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Draw one `N(0, 1)` variate using Box-Muller with a cached spare variate.
    pub fn next_f32(&mut self) -> f32 {
        if let Some(s) = self.spare.take() {
            return s as f32;
        }
        let u1 = self.next_open_unit();
        let u2 = self.next_open_unit();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f64::consts::TAU * u2;
        self.spare = Some(r * theta.sin());
        (r * theta.cos()) as f32
    }

    /// Draw `count` i.i.d. `N(0, 1)` FP32 samples in fresh Box-Muller pairs (clearing any cached
    /// spare first so each batch draw starts cleanly on a pair boundary).
    pub fn next_gaussian_vec(&mut self, count: usize) -> Vec<f32> {
        self.spare = None;
        let mut out = Vec::with_capacity(count);
        while out.len() < count {
            let u1 = self.next_open_unit();
            let u2 = self.next_open_unit();
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = std::f64::consts::TAU * u2;
            out.push((r * theta.cos()) as f32);
            if out.len() < count {
                out.push((r * theta.sin()) as f32);
            }
        }
        out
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
    fn deterministic_normal_rng_matches_scalar_and_batch_and_is_finite() {
        let mut r1 = DeterministicNormalRng::new(1337);
        let mut r2 = DeterministicNormalRng::new(1337);
        let scalar: Vec<f32> = (0..100).map(|_| r1.next_f32()).collect();
        let batch = r2.next_gaussian_vec(100);
        assert_eq!(scalar, batch);
        assert!(batch.iter().all(|v| v.is_finite()));

        let mut r3 = DeterministicNormalRng::with_offset_seed(1337);
        let off = r3.next_gaussian_vec(16);
        assert_ne!(&off[..], &batch[..16]);
        assert!(off.iter().all(|v| v.is_finite()));
    }
}
