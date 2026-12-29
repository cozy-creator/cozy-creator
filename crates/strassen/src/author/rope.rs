//! Unified multi-axis Rotary Positional Embeddings (`strassen::author::rope`, `cr-435`).
//!
//! Canonical `f64` frequency computation cast once to `F32` `(cos, sin)` tables for 1D/2D/3D/4D
//! grids, [`RopeLayout::Interleaved`] & [`RopeLayout::SplitHalf`], optional Llama3/FIBO-2/YaRN
//! [`NtkByParts`] scaling, and token-axis slicing. Strictly `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use std::f64::consts::TAU;

use serde::{Deserialize, Serialize};

use crate::author::host_tensor::HostTensor;
use crate::author::net::{AuthorError, AuthorResult};
use crate::author::pipeline::encode_f32_slice;
use crate::exec::graph::DType;

fn err_op(op: &str, detail: impl Into<String>) -> AuthorError {
    AuthorError::InvalidOp {
        op: op.into(),
        detail: detail.into(),
    }
}
fn err_shape(op: &str, detail: impl Into<String>) -> AuthorError {
    AuthorError::InvalidShape {
        op: op.into(),
        detail: detail.into(),
    }
}

/// Pairing convention for rotary positional embeddings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RopeLayout {
    /// Adjacent even/odd pairs `(2i, 2i + 1)` (FLUX, Qwen-Image-2, FIBO-2, MOSS).
    Interleaved,
    /// Split-half pairs `(i, i + rotary_dim / 2)` (LTX-2.5, Anima/Cosmos, MiniMax-H3, Llama).
    SplitHalf,
}

impl RopeLayout {
    #[inline]
    pub const fn is_interleaved(self) -> bool {
        matches!(self, Self::Interleaved)
    }
    #[inline]
    pub const fn pair_indices(self, pair_idx: usize, rotary_dim: usize) -> (usize, usize) {
        match self {
            Self::Interleaved => (2 * pair_idx, 2 * pair_idx + 1),
            Self::SplitHalf => (pair_idx, pair_idx + rotary_dim / 2),
        }
    }
}

/// Exact Llama3 / YaRN / FIBO-2 NTK-by-parts frequency-band scaling.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NtkByParts {
    pub factor: f64,
    pub low_freq_factor: f64,
    pub high_freq_factor: f64,
    pub original_max_pos: f64,
}

impl NtkByParts {
    #[inline]
    pub const fn new(
        factor: f64,
        low_freq_factor: f64,
        high_freq_factor: f64,
        original_max_pos: f64,
    ) -> Self {
        Self {
            factor,
            low_freq_factor,
            high_freq_factor,
            original_max_pos,
        }
    }

    pub fn validate(&self) -> AuthorResult<()> {
        let ok = self.factor.is_finite()
            && self.factor > 0.0
            && self.low_freq_factor.is_finite()
            && self.high_freq_factor.is_finite()
            && self.low_freq_factor >= 0.0
            && self.high_freq_factor >= self.low_freq_factor
            && self.original_max_pos.is_finite()
            && self.original_max_pos > 0.0;
        if ok {
            Ok(())
        } else {
            Err(err_op("NtkByParts", format!("invalid params: {self:?}")))
        }
    }

    /// Scale base angular frequency `omega` in `f64` (identity when `factor <= 1.0`).
    #[inline]
    pub fn scale_omega(&self, omega: f64) -> f64 {
        if !self.factor.is_finite() || self.factor <= 1.0 || !omega.is_finite() || omega <= 0.0 {
            return omega;
        }
        let rotations = self.original_max_pos / (TAU / omega);
        let span = self.high_freq_factor - self.low_freq_factor;
        let smooth = if !span.is_finite() || span <= 0.0 {
            if rotations >= self.high_freq_factor {
                1.0
            } else {
                0.0
            }
        } else {
            ((rotations - self.low_freq_factor) / span).clamp(0.0, 1.0)
        };
        if smooth >= 1.0 {
            omega
        } else if smooth <= 0.0 {
            omega / self.factor
        } else {
            (1.0 - smooth) * (omega / self.factor) + smooth * omega
        }
    }
}

/// Per-axis rotary specification (`dim`, base `theta`, and optional [`NtkByParts`] scaling).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RopeAxisSpec {
    pub dim: usize,
    pub theta: f64,
    pub ntk_scaling: Option<NtkByParts>,
}

impl RopeAxisSpec {
    #[inline]
    pub const fn new(dim: usize, theta: f64) -> Self {
        Self {
            dim,
            theta,
            ntk_scaling: None,
        }
    }
    #[inline]
    pub const fn with_ntk_by_parts(mut self, ntk: NtkByParts) -> Self {
        self.ntk_scaling = Some(ntk);
        self
    }

    pub fn inv_freqs_f64(&self) -> AuthorResult<Vec<f64>> {
        if self.dim == 0
            || !self.dim.is_multiple_of(2)
            || !self.theta.is_finite()
            || self.theta <= 0.0
        {
            return Err(err_op(
                "RopeAxisSpec",
                format!("invalid dim={} theta={}", self.dim, self.theta),
            ));
        }
        if let Some(ntk) = self.ntk_scaling {
            ntk.validate()?;
        }
        Ok((0..self.dim / 2)
            .map(|i| {
                let base = 1.0_f64 / self.theta.powf((2 * i) as f64 / (self.dim as f64));
                self.ntk_scaling.map_or(base, |ntk| ntk.scale_omega(base))
            })
            .collect())
    }
}

/// Precomputed FP32 `(cos, sin)` tables of logical shape `[seq_len, rotary_dim / 2]`.
#[derive(Debug, Clone, PartialEq)]
pub struct NdRopeTables {
    pub cos_f32: Vec<f32>,
    pub sin_f32: Vec<f32>,
    pub seq_len: usize,
    pub rotary_dim: usize,
    pub layout: RopeLayout,
}

impl NdRopeTables {
    #[inline]
    pub const fn half_dim(&self) -> usize {
        self.rotary_dim / 2
    }
    pub fn cos_bytes(&self, dtype: DType) -> AuthorResult<Vec<u8>> {
        encode_f32_slice(&self.cos_f32, dtype)
    }
    pub fn sin_bytes(&self, dtype: DType) -> AuthorResult<Vec<u8>> {
        encode_f32_slice(&self.sin_f32, dtype)
    }
    pub fn cos_host_tensor(&self, dtype: DType) -> AuthorResult<HostTensor> {
        HostTensor::from_f32_as(&self.cos_f32, [self.seq_len, self.half_dim()], dtype)
    }
    pub fn sin_host_tensor(&self, dtype: DType) -> AuthorResult<HostTensor> {
        HostTensor::from_f32_as(&self.sin_f32, [self.seq_len, self.half_dim()], dtype)
    }

    pub fn slice_tokens(&self, start: usize, len: usize) -> AuthorResult<Self> {
        let end = start
            .checked_add(len)
            .ok_or_else(|| err_shape("slice_tokens", "overflow"))?;
        if end > self.seq_len {
            return Err(err_shape(
                "slice_tokens",
                format!("{start}..{end} > {}", self.seq_len),
            ));
        }
        let h = self.half_dim();
        Ok(Self {
            cos_f32: self.cos_f32[start * h..end * h].to_vec(),
            sin_f32: self.sin_f32[start * h..end * h].to_vec(),
            seq_len: len,
            rotary_dim: self.rotary_dim,
            layout: self.layout,
        })
    }

    /// Host FP32 reference rotation of `[seq_len, heads, head_dim]` in-place.
    pub fn apply_f32(&self, x: &mut [f32], heads: usize, head_dim: usize) -> AuthorResult<()> {
        let expected = self
            .seq_len
            .checked_mul(heads)
            .and_then(|v| v.checked_mul(head_dim))
            .ok_or_else(|| err_shape("apply_f32", "overflow"))?;
        if self.rotary_dim > head_dim || x.len() != expected {
            return Err(err_shape(
                "apply_f32",
                format!("len={} expected={expected}", x.len()),
            ));
        }
        let half = self.half_dim();
        for s in 0..self.seq_len {
            for h in 0..heads {
                let base = (s * heads + h) * head_dim;
                for i in 0..half {
                    let (i0, i1) = self.layout.pair_indices(i, self.rotary_dim);
                    let (x0, x1, c, sn) = (
                        x[base + i0],
                        x[base + i1],
                        self.cos_f32[s * half + i],
                        self.sin_f32[s * half + i],
                    );
                    x[base + i0] = x0 * c - x1 * sn;
                    x[base + i1] = x0 * sn + x1 * c;
                }
            }
        }
        Ok(())
    }
}

/// Canonical N-dimensional multi-axis RoPE table builder (`1D` / `2D` / `3D` / `4D`).
pub struct NdRope;

impl NdRope {
    /// Build N-D `(cos, sin)` tables (`f64` frequency math cast once to `f32`).
    pub fn tables<P: AsRef<[f32]>>(
        axes: &[RopeAxisSpec],
        coords: &[P],
        layout: RopeLayout,
    ) -> AuthorResult<NdRopeTables> {
        if axes.is_empty() {
            return Err(err_op("NdRope::tables", "empty axes"));
        }
        let mut axis_freqs = Vec::with_capacity(axes.len());
        let mut rotary_dim = 0usize;
        for axis in axes {
            axis_freqs.push(axis.inv_freqs_f64()?);
            rotary_dim = rotary_dim
                .checked_add(axis.dim)
                .ok_or_else(|| err_shape("NdRope::tables", "dim overflow"))?;
        }
        let (seq_len, half) = (coords.len(), rotary_dim / 2);
        let cap = seq_len
            .checked_mul(half)
            .ok_or_else(|| err_shape("NdRope::tables", "size overflow"))?;
        let (mut cos_f32, mut sin_f32) = (Vec::with_capacity(cap), Vec::with_capacity(cap));
        for (tok, pos) in coords.iter().enumerate() {
            let p = pos.as_ref();
            if p.len() != axes.len() {
                return Err(err_shape(
                    "NdRope::tables",
                    format!("token {tok}: {} != {} axes", p.len(), axes.len()),
                ));
            }
            for (&coord, freqs) in p.iter().zip(&axis_freqs) {
                if !coord.is_finite() {
                    return Err(err_op(
                        "NdRope::tables",
                        format!("non-finite coord {coord}"),
                    ));
                }
                let cf = f64::from(coord);
                for &w in freqs {
                    let a = cf * w;
                    cos_f32.push(a.cos() as f32);
                    sin_f32.push(a.sin() as f32);
                }
            }
        }
        Ok(NdRopeTables {
            cos_f32,
            sin_f32,
            seq_len,
            rotary_dim,
            layout,
        })
    }

    pub fn tables_1d(
        seq_len: usize,
        dim: usize,
        theta: f64,
        layout: RopeLayout,
    ) -> AuthorResult<NdRopeTables> {
        let coords: Vec<[f32; 1]> = (0..seq_len).map(|i| [i as f32]).collect();
        Self::tables(&[RopeAxisSpec::new(dim, theta)], &coords, layout)
    }

    pub fn tables_2d_grid(
        h: usize,
        w: usize,
        dim_y: usize,
        dim_x: usize,
        theta: f64,
        layout: RopeLayout,
    ) -> AuthorResult<NdRopeTables> {
        let cap = h
            .checked_mul(w)
            .ok_or_else(|| err_shape("tables_2d_grid", "overflow"))?;
        let mut coords = Vec::with_capacity(cap);
        for y in 0..h {
            for x in 0..w {
                coords.push([y as f32, x as f32]);
            }
        }
        Self::tables(
            &[
                RopeAxisSpec::new(dim_y, theta),
                RopeAxisSpec::new(dim_x, theta),
            ],
            &coords,
            layout,
        )
    }

    pub fn tables_3d_frames(
        frames: &[f32],
        h: usize,
        w: usize,
        axes: [RopeAxisSpec; 3],
        layout: RopeLayout,
    ) -> AuthorResult<NdRopeTables> {
        let cap = frames
            .len()
            .checked_mul(h)
            .and_then(|v| v.checked_mul(w))
            .ok_or_else(|| err_shape("tables_3d_frames", "overflow"))?;
        let mut coords = Vec::with_capacity(cap);
        for &f in frames {
            for y in 0..h {
                let yf = y as f32;
                for x in 0..w {
                    coords.push([f, yf, x as f32]);
                }
            }
        }
        Self::tables(&axes, &coords, layout)
    }

    pub fn tables_3d_video(
        t: usize,
        h: usize,
        w: usize,
        axes: [RopeAxisSpec; 3],
        layout: RopeLayout,
    ) -> AuthorResult<NdRopeTables> {
        let frames: Vec<f32> = (0..t).map(|f| f as f32).collect();
        Self::tables_3d_frames(&frames, h, w, axes, layout)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ntk_by_parts_frequency_parity_and_token_slicing() {
        let ntk = NtkByParts::new(4.0, 1.0, 4.0, 64.0);
        let scaled = RopeAxisSpec::new(16, 10_000.0)
            .with_ntk_by_parts(ntk)
            .inv_freqs_f64()
            .unwrap();
        let base = RopeAxisSpec::new(16, 10_000.0).inv_freqs_f64().unwrap();
        assert_eq!(scaled[0], base[0]);
        assert!((scaled[7] - base[7] / 4.0).abs() <= 1e-15);
        for (&ws, &wb) in scaled.iter().zip(&base) {
            let sm = ((64.0 / (TAU / wb) - 1.0) / 3.0).clamp(0.0, 1.0);
            assert!((ws - ((1.0 - sm) * (wb / 4.0) + sm * wb)).abs() <= 1e-15);
        }
        let axes = [
            RopeAxisSpec::new(4, 10_000.0),
            RopeAxisSpec::new(4, 10_000.0).with_ntk_by_parts(ntk),
            RopeAxisSpec::new(4, 10_000.0),
        ];
        let video = NdRope::tables_3d_video(2, 2, 3, axes, RopeLayout::Interleaved).unwrap();
        let by_frames =
            NdRope::tables_3d_frames(&[0.0, 1.0], 2, 3, axes, RopeLayout::Interleaved).unwrap();
        assert_eq!(video, by_frames);
        let signed =
            NdRope::tables_3d_frames(&[-1.0, 0.0, 3.0], 2, 2, axes, RopeLayout::Interleaved)
                .unwrap();
        assert_eq!(signed.seq_len, 12);
        assert_eq!(
            signed.slice_tokens(4, 4).unwrap(),
            NdRope::tables_3d_frames(&[0.0], 2, 2, axes, RopeLayout::Interleaved).unwrap()
        );
        let frame1 = video.slice_tokens(6, 6).unwrap();
        assert_eq!(frame1.cos_f32, video.cos_f32[36..72]);
        assert_eq!(frame1.sin_f32, video.sin_f32[36..72]);
    }

    #[test]
    fn split_half_vs_interleaved_layout_and_norm_preservation() {
        let inter = NdRope::tables_2d_grid(2, 2, 4, 4, 10_000.0, RopeLayout::Interleaved).unwrap();
        let split = NdRope::tables_2d_grid(2, 2, 4, 4, 10_000.0, RopeLayout::SplitHalf).unwrap();
        assert_eq!(
            (&inter.cos_f32, &inter.sin_f32),
            (&split.cos_f32, &split.sin_f32)
        );
        assert_eq!(
            (
                inter.cos_bytes(DType::F32).unwrap().len(),
                split.sin_bytes(DType::Bf16).unwrap().len()
            ),
            (64, 32)
        );
        let mut out_i: Vec<f32> = (0..32).map(|i| (i as f32) * 0.25 - 3.5).collect();
        let mut out_s = vec![0.0_f32; 32];
        for t in 0..4 {
            for i in 0..4 {
                out_s[t * 8 + i] = out_i[t * 8 + 2 * i];
                out_s[t * 8 + 4 + i] = out_i[t * 8 + 2 * i + 1];
            }
        }
        let n0: f32 = out_i.iter().map(|v| v * v).sum::<f32>().sqrt();
        inter.apply_f32(&mut out_i, 1, 8).unwrap();
        split.apply_f32(&mut out_s, 1, 8).unwrap();
        assert!((n0 - out_i.iter().map(|v| v * v).sum::<f32>().sqrt()).abs() < 1e-5);
        for t in 0..4 {
            for i in 0..4 {
                assert!((out_i[t * 8 + 2 * i] - out_s[t * 8 + i]).abs() < 1e-6);
                assert!((out_i[t * 8 + 2 * i + 1] - out_s[t * 8 + 4 + i]).abs() < 1e-6);
            }
        }
    }
}
