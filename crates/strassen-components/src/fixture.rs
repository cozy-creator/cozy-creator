//! Deterministic synthetic fixture generators, SplitMix64 + Box-Muller Gaussian PRNG,
//! IEEE-754 `f16`/`bf16`/`f32` byte converters, and rectified-flow start-latent noising.

use strassen::scheduler::{bf16_bits_to_f32, f32_to_bf16_bits};

use crate::{Error, Result};

/// Stateless SplitMix64 mixing step (`x -> splitmix64(x)`).
#[inline]
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Deterministic xorshift64* uniform `[-scale, scale]` FP32 vector for synthetic tests & benchmarks.
pub fn deterministic_f32_vec(seed: u64, count: usize, scale: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(count);
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    for _ in 0..count {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let sample = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
        let unit = ((sample >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0;
        out.push(unit * scale);
    }
    out
}

fn deterministic_bf16_vec_from_state(mut state: u64, elems: usize, scale: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(elems * 2);
    for _ in 0..elems {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let sample = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
        let unit = ((sample >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0;
        out.extend_from_slice(&f32_to_bf16_bits(unit * scale).to_le_bytes());
    }
    out
}

/// Deterministic xorshift64* uniform `[-scale, scale]` little-endian BF16 byte buffer (`elems * 2` B),
/// initialized with `seed.wrapping_add(0x9e37_79b9_7f4a_7c15)`.
pub fn deterministic_bf16_vec(seed: u64, elems: usize, scale: f32) -> Vec<u8> {
    deterministic_bf16_vec_from_state(seed.wrapping_add(0x9e37_79b9_7f4a_7c15), elems, scale)
}

/// Deterministic xorshift64* uniform `[-scale, scale]` little-endian BF16 byte buffer (`elems * 2` B),
/// initialized with `seed ^ 0x9e37_79b9_7f4a_7c15` (preserving exact `qwen-image-2` seed parity).
pub fn deterministic_bf16_vec_xor(seed: u64, elems: usize, scale: f32) -> Vec<u8> {
    deterministic_bf16_vec_from_state(seed ^ 0x9e37_79b9_7f4a_7c15, elems, scale)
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

/// Encode an `f32` slice as little-endian BF16 bytes (`vals.len() * 2` B).
pub fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
    }
    out
}

/// Decode little-endian BF16 bytes into `Vec<f32>` (ignores any trailing odd byte).
pub fn bf16_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| bf16_bits_to_f32(u16::from_le_bytes(b)))
        .collect()
}

/// Exact IEEE-754 binary32 -> binary16 (round-to-nearest-even) conversion in safe Rust.
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        // Inf or NaN.
        if mant == 0 {
            return sign | 0x7C00;
        }
        let payload = ((mant >> 13) as u16) | 0x0200;
        return sign | 0x7C00 | payload;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00; // Overflow -> Inf
    }
    if unbiased < -25 {
        return sign; // Strictly below half the smallest subnormal (2^-25) -> signed zero
    }
    if unbiased < -14 {
        // Subnormal binary16.
        let shift = (-14 - unbiased) as u32;
        let full_mant = mant | 0x0080_0000;
        let total_shift = shift + 13;
        let half_mant = full_mant >> total_shift;
        let rem_mask = (1u32 << total_shift) - 1;
        let rem = full_mant & rem_mask;
        let halfway = 1u32 << (total_shift - 1);
        let rounded = if rem > halfway || (rem == halfway && (half_mant & 1) != 0) {
            half_mant + 1
        } else {
            half_mant
        };
        return sign | (rounded as u16);
    }

    // Normal binary16.
    let f16_exp = (unbiased + 15) as u32;
    let half_mant = mant >> 13;
    let rem = mant & 0x1FFF;
    let mut combined = (f16_exp << 10) | half_mant;
    if rem > 0x1000 || (rem == 0x1000 && (half_mant & 1) != 0) {
        combined += 1;
    }
    sign | (combined as u16)
}

/// Exact IEEE-754 binary16 -> binary32 conversion in safe Rust (normals, subnormals, inf, NaN).
#[inline]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);

    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal -> normalize.
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            let f32_exp = ((e + 127) as u32) << 23;
            sign | f32_exp | (m << 13)
        }
    } else if exp == 31 {
        if mant == 0 {
            sign | 0x7F80_0000
        } else {
            sign | 0x7FC0_0000 | (mant << 13)
        }
    } else {
        let f32_exp = (exp + 112) << 23;
        sign | f32_exp | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

/// Convert raw little-endian bytes of `F16`, `BF16`, or `F32` tensor data into little-endian BF16 bytes.
pub fn convert_bytes_to_bf16(dtype_name: &str, raw: &[u8]) -> Result<Vec<u8>> {
    match dtype_name {
        "BF16" | "bf16" => {
            if !raw.len().is_multiple_of(2) {
                return Err(Error::Config(format!(
                    "BF16 tensor byte length {} is not even",
                    raw.len()
                )));
            }
            Ok(raw.to_vec())
        }
        "F16" | "f16" => {
            if !raw.len().is_multiple_of(2) {
                return Err(Error::Config(format!(
                    "F16 tensor byte length {} is not even",
                    raw.len()
                )));
            }
            let mut out = Vec::with_capacity(raw.len());
            for &[lo, hi] in raw.as_chunks::<2>().0 {
                let f = f16_bits_to_f32(u16::from_le_bytes([lo, hi]));
                out.extend_from_slice(&f32_to_bf16_bits(f).to_le_bytes());
            }
            Ok(out)
        }
        "F32" | "f32" => {
            if !raw.len().is_multiple_of(4) {
                return Err(Error::Config(format!(
                    "F32 tensor byte length {} is not a multiple of 4",
                    raw.len()
                )));
            }
            let mut out = Vec::with_capacity(raw.len() / 2);
            for &[b0, b1, b2, b3] in raw.as_chunks::<4>().0 {
                let f = f32::from_le_bytes([b0, b1, b2, b3]);
                out.extend_from_slice(&f32_to_bf16_bits(f).to_le_bytes());
            }
            Ok(out)
        }
        other => Err(Error::Config(format!(
            "unsupported tensor dtype {other:?} for BF16 conversion"
        ))),
    }
}

/// Convert raw little-endian bytes of `F32`, `BF16`, or `F16` tensor data into `Vec<f32>`.
pub fn convert_bytes_to_f32(dtype_name: &str, raw: &[u8]) -> Result<Vec<f32>> {
    match dtype_name {
        "F32" | "f32" => {
            if !raw.len().is_multiple_of(4) {
                return Err(Error::Config(format!(
                    "F32 tensor byte length {} is not a multiple of 4",
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect())
        }
        "BF16" | "bf16" => {
            if !raw.len().is_multiple_of(2) {
                return Err(Error::Config(format!(
                    "BF16 tensor byte length {} is not even",
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| bf16_bits_to_f32(u16::from_le_bytes(b)))
                .collect())
        }
        "F16" | "f16" => {
            if !raw.len().is_multiple_of(2) {
                return Err(Error::Config(format!(
                    "F16 tensor byte length {} is not even",
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| f16_bits_to_f32(u16::from_le_bytes(b)))
                .collect())
        }
        other => Err(Error::Config(format!(
            "unsupported tensor dtype {other:?} for F32 conversion"
        ))),
    }
}

/// Rectified-flow img2img / upscale start latent noising from BF16 start latents and BF16 noise:
/// `x = bf16((1.0 - t0) * start_f32 + t0 * noise_f32)`.
pub fn noise_start_latent_bf16(
    start_bf16: &[u8],
    noise_bf16: &[u8],
    t0: f64,
) -> Result<Vec<u8>> {
    if !t0.is_finite() || !(0.0..=1.0).contains(&t0) {
        return Err(Error::Config(format!(
            "start noising timestep t0 must be in [0, 1], got {t0}"
        )));
    }
    if start_bf16.len() != noise_bf16.len() || !start_bf16.len().is_multiple_of(2) {
        return Err(Error::Config(format!(
            "start_bf16 ({} B) and noise_bf16 ({} B) must have equal even byte lengths",
            start_bf16.len(),
            noise_bf16.len()
        )));
    }
    let keep = (1.0 - t0) as f32;
    let add = t0 as f32;
    let mut out = Vec::with_capacity(start_bf16.len());
    for (&s_b, &n_b) in start_bf16
        .as_chunks::<2>()
        .0
        .iter()
        .zip(noise_bf16.as_chunks::<2>().0.iter())
    {
        let s = bf16_bits_to_f32(u16::from_le_bytes(s_b));
        let n = bf16_bits_to_f32(u16::from_le_bytes(n_b));
        out.extend_from_slice(&f32_to_bf16_bits(keep * s + add * n).to_le_bytes());
    }
    Ok(out)
}

/// Rectified-flow img2img / upscale start latent noising directly from f32 start latents and BF16
/// noise: `x = bf16((1.0 - t0) * start_f32 + t0 * noise_f32)`.
pub fn noise_start_latent_f32_to_bf16(
    start_f32: &[f32],
    noise_bf16: &[u8],
    t0: f64,
) -> Result<Vec<u8>> {
    if !t0.is_finite() || !(0.0..=1.0).contains(&t0) {
        return Err(Error::Config(format!(
            "start noising timestep t0 must be in [0, 1], got {t0}"
        )));
    }
    if start_f32.len() * 2 != noise_bf16.len() {
        return Err(Error::Config(format!(
            "start_f32 ({} elems) does not match noise_bf16 ({} B)",
            start_f32.len(),
            noise_bf16.len()
        )));
    }
    let keep = (1.0 - t0) as f32;
    let add = t0 as f32;
    let mut out = Vec::with_capacity(noise_bf16.len());
    for (&s, &n_b) in start_f32.iter().zip(noise_bf16.as_chunks::<2>().0.iter()) {
        let n = bf16_bits_to_f32(u16::from_le_bytes(n_b));
        out.extend_from_slice(&f32_to_bf16_bits(keep * s + add * n).to_le_bytes());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_f32_and_bf16_vecs_match_and_are_reproducible() {
        let f32s = deterministic_f32_vec(42, 64, 0.5);
        let bf16s = deterministic_bf16_vec(42, 64, 0.5);
        assert_eq!(bf16s, f32_to_bf16_bytes(&f32s));
        assert_eq!(bf16s, deterministic_bf16_vec(42, 64, 0.5));
        assert_ne!(bf16s, deterministic_bf16_vec(43, 64, 0.5));
        for &v in &f32s {
            assert!(v.is_finite() && (-0.5..=0.5).contains(&v));
        }
    }

    #[test]
    fn deterministic_normal_rng_matches_scalar_and_batch_and_is_finite() {
        let mut r1 = DeterministicNormalRng::new(1337);
        let mut r2 = DeterministicNormalRng::new(1337);
        let scalar: Vec<f32> = (0..100).map(|_| r1.next_f32()).collect();
        let batch = r2.next_gaussian_vec(100);
        assert_eq!(scalar, batch);
        assert!(batch.iter().all(|v| v.is_finite()));

        // Offset seed produces a distinct finite stream.
        let mut r3 = DeterministicNormalRng::with_offset_seed(1337);
        let off = r3.next_gaussian_vec(16);
        assert_ne!(&off[..], &batch[..16]);
        assert!(off.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn f16_and_bf16_byte_converters_round_trip() {
        assert_eq!(f16_bits_to_f32(0x3c00), 1.0);
        assert_eq!(f16_bits_to_f32(0xbc00), -1.0);
        assert_eq!(f16_bits_to_f32(0x0000), 0.0);
        assert_eq!(f16_bits_to_f32(0x3800), 0.5);
        assert_eq!(f32_to_f16_bits(1.0), 0x3c00);
        assert_eq!(f32_to_f16_bits(-1.0), 0xbc00);
        assert_eq!(f32_to_f16_bits(0.5), 0x3800);
        assert!(f16_bits_to_f32(f32_to_f16_bits(f32::NAN)).is_nan());
        assert!(f16_bits_to_f32(f32_to_f16_bits(f32::INFINITY)).is_infinite());

        let vals = [0.0_f32, 1.0, -2.5, 0.125];
        let f32_raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let bf16 = convert_bytes_to_bf16("F32", &f32_raw).unwrap();
        assert_eq!(bf16, f32_to_bf16_bytes(&vals));
        let back = convert_bytes_to_f32("BF16", &bf16).unwrap();
        assert_eq!(back, bf16_bytes_to_f32(&bf16));
        assert_eq!(back, vals);

        let f16_raw: Vec<u8> = vals
            .iter()
            .flat_map(|&v| f32_to_f16_bits(v).to_le_bytes())
            .collect();
        assert_eq!(convert_bytes_to_f32("f16", &f16_raw).unwrap(), vals);
        assert_eq!(convert_bytes_to_bf16("f16", &f16_raw).unwrap(), bf16);
        assert!(convert_bytes_to_bf16("i8", &[]).is_err());
        assert!(convert_bytes_to_f32("f32", &[0, 1, 2]).is_err());
    }

    #[test]
    fn noise_start_latent_matches_bf16_and_f32_endpoints() {
        let start = [1.0_f32, -2.0, 0.5, 4.0];
        let noise = [-1.0_f32, 2.0, 1.5, 0.0];
        let start_bf16 = f32_to_bf16_bytes(&start);
        let noise_bf16 = f32_to_bf16_bytes(&noise);

        let at0 = noise_start_latent_bf16(&start_bf16, &noise_bf16, 0.0).unwrap();
        assert_eq!(at0, start_bf16);
        let at1 = noise_start_latent_bf16(&start_bf16, &noise_bf16, 1.0).unwrap();
        assert_eq!(at1, noise_bf16);
        let mid_bf16 = noise_start_latent_bf16(&start_bf16, &noise_bf16, 0.5).unwrap();
        let mid_f32 = noise_start_latent_f32_to_bf16(&start, &noise_bf16, 0.5).unwrap();
        assert_eq!(mid_bf16, mid_f32);
        assert_eq!(bf16_bytes_to_f32(&mid_bf16), vec![0.0, 0.0, 1.0, 2.0]);
        assert!(noise_start_latent_bf16(&start_bf16, &noise_bf16, 1.5).is_err());
    }
}
