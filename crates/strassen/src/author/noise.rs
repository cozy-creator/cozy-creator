//! Package-declared logical noise descriptors & bit-exact generators (`API-REVISION.md` A4,
//! `cr-444` Spec #2, `review-5400-author.md` S8).
//!
//! Model math always owns exact latent geometry, dtype, generator algorithm, and draw order;
//! there is ZERO hardcoded 4-channel `Canvas` noise shortcut.
//! Strictly `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use cozytensors::sha256::Sha256;
use serde::{Deserialize, Serialize};

use crate::author::net::{AuthorError, AuthorResult};
use crate::author::pipeline::encode_f32_slice;
use crate::exec::graph::{DType, TensorDesc};
use crate::toolkit::noise::TorchCpuRng;

/// Declared pseudo-random normal generator algorithm (`API-REVISION.md` A4).
///
/// The runtime fills bit-exactly using the declared generator and never substitutes another RNG.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Rng {
    /// PyTorch CPU `MT19937` + ATen Box-Muller (`torch.Generator("cpu")`).
    TorchCpu,
    /// Counter-based 10-round Philox-4x32-10 + Box-Muller (O(1) seekable by `(seed, stream, offset)`).
    Philox4x32,
    /// SplitMix64 + Box-Muller (O(1) seekable by `(seed, stream, offset)`).
    SplitMix64BoxMuller,
    /// Xorshift128+ + Box-Muller.
    Xorshift128Plus,
}

impl Rng {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TorchCpu => "torch_cpu",
            Self::Philox4x32 => "philox_4x32",
            Self::SplitMix64BoxMuller => "splitmix64_box_muller",
            Self::Xorshift128Plus => "xorshift128_plus",
        }
    }
}

/// Deterministic generator stream key (`offset` counts previously drawn elements) (`API-REVISION.md` A4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct NoiseKey {
    pub seed: u64,
    pub stream: u32,
    pub offset: u64,
}

impl NoiseKey {
    #[inline]
    pub const fn new(seed: u64, stream: u32, offset: u64) -> Self {
        Self {
            seed,
            stream,
            offset,
        }
    }
}

/// Explicit logical noise descriptor passed to [`crate::prelude::Request::noise`] (`API-REVISION.md` A4).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct NoiseSpec {
    pub rng: Rng,
    pub key: NoiseKey,
    pub shape: Vec<usize>,
    pub dtype: DType,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draw_order: Option<Vec<usize>>,
}

impl NoiseSpec {
    /// Construct an explicit noise specification.
    pub fn new(rng: Rng, key: NoiseKey, shape: impl Into<Vec<usize>>, dtype: DType) -> Self {
        Self {
            rng,
            key,
            shape: shape.into(),
            dtype,
            draw_order: None,
        }
    }

    /// Convenience for [`Rng::TorchCpu`] at `(seed, stream=0, offset=0)` with explicit shape & dtype.
    pub fn torch_cpu(seed: u64, shape: impl Into<Vec<usize>>, dtype: DType) -> Self {
        Self::new(Rng::TorchCpu, NoiseKey::new(seed, 0, 0), shape, dtype)
    }

    /// Declare an explicit axis permutation in which elements are drawn before transposing into
    /// `self.shape`.
    pub fn with_draw_order(mut self, order: impl Into<Vec<usize>>) -> Self {
        self.draw_order = Some(order.into());
        self
    }

    /// Validate geometry, dtype, and optional `draw_order` permutation, returning the logical [`TensorDesc`].
    pub fn tensor_desc(&self) -> AuthorResult<TensorDesc> {
        if self.shape.is_empty() || self.shape.contains(&0) {
            return Err(AuthorError::InvalidShape {
                op: "Request::noise".into(),
                detail: format!(
                    "noise shape {:?} must be non-empty with positive extents",
                    self.shape
                ),
            });
        }
        if !matches!(self.dtype, DType::F32 | DType::Bf16 | DType::Fp16) {
            return Err(AuthorError::InvalidOp {
                op: "Request::noise".into(),
                detail: format!(
                    "noise dtype must be floating-point (F32/Bf16/Fp16), got {}",
                    self.dtype
                ),
            });
        }
        if let Some(ref order) = self.draw_order {
            validate_permutation(order, self.shape.len())?;
        }
        let desc = TensorDesc::contiguous(self.shape.clone(), self.dtype);
        let _ = desc.numel()?;
        Ok(desc)
    }

    /// Stable SHA-256 content lineage digest for engine-owned `.reusable()` caching (A17).
    pub fn lineage_digest(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"strassen.noise/1:");
        h.update(self.rng.as_str().as_bytes());
        h.update(&self.key.seed.to_le_bytes());
        h.update(&self.key.stream.to_le_bytes());
        h.update(&self.key.offset.to_le_bytes());
        h.update(&(self.shape.len() as u64).to_le_bytes());
        for &d in &self.shape {
            h.update(&(d as u64).to_le_bytes());
        }
        h.update(self.dtype.as_str().as_bytes());
        if let Some(ref ord) = self.draw_order {
            h.update(&[1u8]);
            for &ax in ord {
                h.update(&(ax as u64).to_le_bytes());
            }
        } else {
            h.update(&[0u8]);
        }
        h.finish()
    }
}

/// Host cursor preserving exact ordered upstream draw sequences across multiple `req.noise(&spec)`
/// calls (e.g. H3 cond -> video -> audio, or HiDream initial draw -> per-step draws) (`API-REVISION.md` A4).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct NoiseStream {
    rng: Rng,
    seed: u64,
    stream: u32,
    offset: u64,
}

impl NoiseStream {
    /// Start a deterministic noise cursor at `offset = 0`.
    #[inline]
    pub const fn new(rng: Rng, seed: u64, stream: u32) -> Self {
        Self {
            rng,
            seed,
            stream,
            offset: 0,
        }
    }

    /// Produce the next [`NoiseSpec`] for `(shape, dtype)` and advance `offset` by `numel`.
    pub fn next(&mut self, shape: &[usize], dtype: DType) -> NoiseSpec {
        let key = NoiseKey::new(self.seed, self.stream, self.offset);
        let count: u64 = shape
            .iter()
            .fold(1u64, |acc, &d| acc.saturating_mul(d as u64));
        self.offset = self.offset.saturating_add(count);
        NoiseSpec {
            rng: self.rng,
            key,
            shape: shape.to_vec(),
            dtype,
            draw_order: None,
        }
    }

    /// Produce the next [`NoiseSpec`] with an explicit axis `draw_order` permutation and advance `offset`.
    pub fn next_ordered(
        &mut self,
        shape: &[usize],
        dtype: DType,
        draw_order: Vec<usize>,
    ) -> NoiseSpec {
        let mut spec = self.next(shape, dtype);
        spec.draw_order = Some(draw_order);
        spec
    }

    #[inline]
    pub const fn rng(&self) -> Rng {
        self.rng
    }
    #[inline]
    pub const fn seed(&self) -> u64 {
        self.seed
    }
    #[inline]
    pub const fn stream(&self) -> u32 {
        self.stream
    }
    #[inline]
    pub const fn offset(&self) -> u64 {
        self.offset
    }

    /// Derive a deterministic per-step [`NoiseSpec`] keyed by `(stream, slot, schedule_index, stage)`
    /// so retries produce identical bits (`API-REVISION` A4).
    pub(crate) fn step_spec(
        &self,
        slot: u32,
        schedule_index: usize,
        stage: u8,
        shape: &[usize],
        dtype: DType,
    ) -> NoiseSpec {
        let mut h = self
            .seed
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .wrapping_add(u64::from(self.stream).wrapping_mul(0xbf58_476d_1ce4_e5b9))
            .wrapping_add(u64::from(slot).wrapping_mul(0x94d0_49bb_1331_11eb))
            .wrapping_add((schedule_index as u64).wrapping_mul(0x517c_c1b7_2722_0a95))
            .wrapping_add(u64::from(stage).wrapping_mul(0x2545_f491_4f6c_dd1d))
            .wrapping_add(self.offset);
        h ^= h >> 30;
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= h >> 27;
        h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^= h >> 31;
        NoiseSpec {
            rng: self.rng,
            key: NoiseKey {
                seed: h,
                stream: slot,
                offset: 0,
            },
            shape: shape.to_vec(),
            dtype,
            draw_order: None,
        }
    }
}

fn validate_permutation(order: &[usize], rank: usize) -> AuthorResult<()> {
    if order.len() != rank {
        return Err(AuthorError::InvalidShape {
            op: "Request::noise".into(),
            detail: format!("draw_order {:?} length != shape rank {rank}", order),
        });
    }
    let mut seen = vec![false; rank];
    for &ax in order {
        if ax >= rank || seen[ax] {
            return Err(AuthorError::InvalidShape {
                op: "Request::noise".into(),
                detail: format!(
                    "draw_order {:?} is not a valid permutation of 0..{rank}",
                    order
                ),
            });
        }
        seen[ax] = true;
    }
    Ok(())
}

/// Fill deterministic standard-normal `f32` samples matching `spec` bit-for-bit
/// (including optional `draw_order` permutation).
pub(crate) fn fill_noise_f32(spec: &NoiseSpec) -> AuthorResult<Vec<f32>> {
    let desc = spec.tensor_desc()?;
    let numel = desc.numel()?;

    let mut vals = match spec.rng {
        Rng::TorchCpu => fill_torch_cpu(spec.key, numel)?,
        Rng::Philox4x32 => fill_philox_4x32(spec.key, numel),
        Rng::SplitMix64BoxMuller => fill_splitmix64_box_muller(spec.key, numel),
        Rng::Xorshift128Plus => fill_xorshift128_plus(spec.key, numel)?,
    };

    if let Some(ref order) = spec.draw_order {
        vals = permute_draw_order(&vals, &spec.shape, order);
    }

    Ok(vals)
}

/// Fill deterministic standard-normal `N(0, 1)` samples matching `spec` bit-for-bit and encode
/// them in `spec.dtype`.
pub(crate) fn generate_noise_bytes(spec: &NoiseSpec) -> AuthorResult<(TensorDesc, Vec<u8>)> {
    let desc = spec.tensor_desc()?;
    let vals = fill_noise_f32(spec)?;
    let bytes = encode_f32_slice(&vals, spec.dtype)?;
    Ok((desc, bytes))
}

fn fill_torch_cpu(key: NoiseKey, numel: usize) -> AuthorResult<Vec<f32>> {
    let effective_seed = if key.stream == 0 {
        key.seed
    } else {
        splitmix64_step(key.seed ^ (u64::from(key.stream).wrapping_mul(0x9e37_79b9_7f4a_7c15)))
    };
    let mut rng = TorchCpuRng::manual_seed(effective_seed);
    let offset = usize::try_from(key.offset).map_err(|_| AuthorError::InvalidShape {
        op: "Request::noise".into(),
        detail: format!("TorchCpu noise offset {} overflows usize", key.offset),
    })?;
    if offset == 0 {
        return Ok(rng.randn_f32(numel));
    }
    // Preserve exact contiguous stream continuity by skipping `offset` elements before drawing.
    let total = offset
        .checked_add(numel)
        .ok_or_else(|| AuthorError::InvalidShape {
            op: "Request::noise".into(),
            detail: "TorchCpu noise offset + numel overflow".into(),
        })?;
    let all = rng.randn_f32(total);
    Ok(all[offset..].to_vec())
}

#[inline]
fn splitmix64_step(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline]
fn u32_to_uniform_open01(bits: u32) -> f64 {
    // Map u32 strictly into (0, 1] for log-safe Box-Muller.
    const SCALE: f64 = 1.0 / ((1u64 << 32) as f64);
    (f64::from(bits) + 0.5) * SCALE
}

#[inline]
fn u64_to_uniform_open01(bits: u64) -> f64 {
    const MASK: u64 = (1u64 << 53) - 1;
    const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
    (((bits >> 11) & MASK) as f64 + 0.5) * SCALE
}

#[inline]
fn box_muller_pair(u1: f64, u2: f64) -> (f32, f32) {
    let r = (-2.0_f64 * u1.ln()).sqrt();
    let theta = 2.0_f64 * std::f64::consts::PI * u2;
    ((r * theta.cos()) as f32, (r * theta.sin()) as f32)
}

/// Standard 10-round Philox-4x32-10 counter-based block cipher (Salmon et al., SC11).
fn philox_4x32_10(mut ctr: [u32; 4], mut key: [u32; 2]) -> [u32; 4] {
    const M0: u64 = 0xD251_1F53;
    const M1: u64 = 0xCD9E_8D57;
    const W0: u32 = 0x9E37_79B9;
    const W1: u32 = 0xBB67_AE85;

    for _ in 0..10 {
        let p0 = M0.wrapping_mul(u64::from(ctr[0]));
        let p1 = M1.wrapping_mul(u64::from(ctr[2]));
        let lo0 = p0 as u32;
        let hi0 = (p0 >> 32) as u32;
        let lo1 = p1 as u32;
        let hi1 = (p1 >> 32) as u32;
        ctr = [hi1 ^ ctr[1] ^ key[0], lo1, hi0 ^ ctr[3] ^ key[1], lo0];
        key[0] = key[0].wrapping_add(W0);
        key[1] = key[1].wrapping_add(W1);
    }
    ctr
}

fn fill_philox_4x32(key: NoiseKey, numel: usize) -> Vec<f32> {
    let k = [key.seed as u32, (key.seed >> 32) as u32];
    let mut out = Vec::with_capacity(numel);
    for idx in 0..numel {
        let global = key.offset.wrapping_add(idx as u64);
        let block = global / 4;
        let lane = (global % 4) as usize;
        let ctr = [block as u32, (block >> 32) as u32, key.stream, 0u32];
        let words = philox_4x32_10(ctr, k);
        let pair_base = (lane / 2) * 2;
        let (n0, n1) = box_muller_pair(
            u32_to_uniform_open01(words[pair_base]),
            u32_to_uniform_open01(words[pair_base + 1]),
        );
        out.push(if lane % 2 == 0 { n0 } else { n1 });
    }
    out
}

fn fill_splitmix64_box_muller(key: NoiseKey, numel: usize) -> Vec<f32> {
    let base_seed = key
        .seed
        .wrapping_add(u64::from(key.stream).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    let mut out = Vec::with_capacity(numel);
    for idx in 0..numel {
        let global = key.offset.wrapping_add(idx as u64);
        let pair = global / 2;
        let lane = global % 2;
        let s0 = base_seed.wrapping_add(pair.wrapping_mul(2).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let w0 = splitmix64_step(s0);
        let w1 = splitmix64_step(s0.wrapping_add(0x9e37_79b9_7f4a_7c15));
        let (n0, n1) = box_muller_pair(u64_to_uniform_open01(w0), u64_to_uniform_open01(w1));
        out.push(if lane == 0 { n0 } else { n1 });
    }
    out
}

fn fill_xorshift128_plus(key: NoiseKey, numel: usize) -> AuthorResult<Vec<f32>> {
    let seed_mix = key
        .seed
        .wrapping_add(u64::from(key.stream).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    let mut s0 = splitmix64_step(seed_mix);
    let mut s1 = splitmix64_step(s0);
    if s0 == 0 && s1 == 0 {
        s0 = 0x9e37_79b9_7f4a_7c15;
    }
    let mut next_u64 = || -> u64 {
        let mut x = s0;
        let y = s1;
        s0 = y;
        x ^= x << 23;
        x ^= x >> 17;
        x ^= y ^ (y >> 26);
        s1 = x;
        x.wrapping_add(y)
    };
    let offset = usize::try_from(key.offset).map_err(|_| AuthorError::InvalidShape {
        op: "Request::noise".into(),
        detail: format!("Xorshift128Plus offset {} overflows usize", key.offset),
    })?;
    let skip_pairs = offset / 2;
    for _ in 0..skip_pairs {
        let _ = next_u64();
        let _ = next_u64();
    }
    let mut out = Vec::with_capacity(numel);
    let mut cached: Option<f32> = None;
    if offset % 2 == 1 {
        let (_, n1) = box_muller_pair(
            u64_to_uniform_open01(next_u64()),
            u64_to_uniform_open01(next_u64()),
        );
        cached = Some(n1);
    }
    while out.len() < numel {
        if let Some(c) = cached.take() {
            out.push(c);
            continue;
        }
        let (n0, n1) = box_muller_pair(
            u64_to_uniform_open01(next_u64()),
            u64_to_uniform_open01(next_u64()),
        );
        out.push(n0);
        if out.len() < numel {
            out.push(n1);
        }
    }
    Ok(out)
}

/// Rearrange elements drawn in `draw_order` axis order into row-major `shape`.
fn permute_draw_order(drawn: &[f32], shape: &[usize], order: &[usize]) -> Vec<f32> {
    let rank = shape.len();
    if order.iter().enumerate().all(|(i, &ax)| i == ax) {
        return drawn.to_vec();
    }
    let draw_shape: Vec<usize> = order.iter().map(|&ax| shape[ax]).collect();
    let mut target_strides = vec![1usize; rank];
    for i in (0..rank.saturating_sub(1)).rev() {
        target_strides[i] = target_strides[i + 1] * shape[i + 1];
    }
    let mut out = vec![0.0_f32; drawn.len()];
    let mut draw_coords = vec![0usize; rank];
    for &val in drawn {
        let mut dst_idx = 0usize;
        for (draw_ax, &target_ax) in order.iter().enumerate() {
            dst_idx += draw_coords[draw_ax] * target_strides[target_ax];
        }
        out[dst_idx] = val;
        for ax in (0..rank).rev() {
            draw_coords[ax] += 1;
            if draw_coords[ax] < draw_shape[ax] {
                break;
            }
            draw_coords[ax] = 0;
        }
    }
    out
}
