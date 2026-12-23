//! Generic linear latent-to-RGB step previewer (`LatentRgbPreviewer`) enabling live previews
//! across all diffusion latent spaces by construction.

#![forbid(unsafe_code)]

use strassen::tensor::Tensor;
use strassen::StepCtx;

use crate::error::{ModelError, Result};

/// One RGB8 live denoising preview frame emitted by [`crate::DenoiseLoop`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreviewFrame {
    pub step: usize,
    pub total_steps: usize,
    pub width: u32,
    pub height: u32,
    pub rgb8: Vec<u8>,
}

/// Linear channel-to-RGB projection (`rgb[y,x] = clamp(bias + sum_c latent[c,y,x] * factors[c])`)
/// for fast in-loop denoising previews without invoking the full VAE decoder.
#[derive(Debug, Clone, PartialEq)]
pub struct LatentRgbPreviewer {
    factors: Vec<[f32; 3]>,
    bias: [f32; 3],
}

impl LatentRgbPreviewer {
    /// Construct a previewer from per-channel `[R, G, B]` linear weights and an RGB bias in
    /// `[-1, 1]` pixel space.
    pub fn from_factors(factors: Vec<[f32; 3]>, bias: [f32; 3]) -> Result<Self> {
        if factors.is_empty() {
            return Err(ModelError::InvalidInput(
                "LatentRgbPreviewer requires at least one channel factor".into(),
            ));
        }
        Ok(Self { factors, bias })
    }

    /// Identity 3-channel RGB previewer (maps `C >= 3` first 3 channels directly from `[-1, 1]`).
    pub fn identity_rgb() -> Self {
        Self {
            factors: vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            bias: [0.0, 0.0, 0.0],
        }
    }

    pub fn channel_count(&self) -> usize {
        self.factors.len()
    }

    /// Project a planar `[C, H, W]` FP32 latent buffer to interleaved RGB8 (`H * W * 3` bytes).
    pub fn render_chw_f32(
        &self,
        latent_chw: &[f32],
        channels: usize,
        height: usize,
        width: usize,
    ) -> Result<Vec<u8>> {
        let spatial = height.saturating_mul(width);
        let expected = channels.saturating_mul(spatial);
        if latent_chw.len() != expected {
            return Err(ModelError::InvalidInput(format!(
                "LatentRgbPreviewer expected {expected} elements for [{channels}, {height}, {width}], got {}",
                latent_chw.len()
            )));
        }
        let used_c = channels.min(self.factors.len());
        let mut rgb = vec![0u8; spatial * 3];
        for idx in 0..spatial {
            let mut r = self.bias[0];
            let mut g = self.bias[1];
            let mut b = self.bias[2];
            for c in 0..used_c {
                let v = latent_chw[c * spatial + idx];
                let f = self.factors[c];
                r += v * f[0];
                g += v * f[1];
                b += v * f[2];
            }
            let to_u8 = |v: f32| -> u8 {
                if !v.is_finite() {
                    return 0;
                }
                (((v * 0.5 + 0.5).clamp(0.0, 1.0)) * 255.0).round() as u8
            };
            let base = idx * 3;
            rgb[base] = to_u8(r);
            rgb[base + 1] = to_u8(g);
            rgb[base + 2] = to_u8(b);
        }
        Ok(rgb)
    }

    /// Render a `[1, C, H, W]` or `[C, H, W]` Strassen [`Tensor`] into an RGB8 preview buffer.
    pub fn render_tensor(&self, ctx: &StepCtx, latent: &Tensor) -> Result<(u32, u32, Vec<u8>)> {
        let (c, h, w) = match latent.shape() {
            [1, c, h, w] => (*c, *h, *w),
            [c, h, w] => (*c, *h, *w),
            other => {
                return Err(ModelError::InvalidInput(format!(
                    "LatentRgbPreviewer expects [1, C, H, W] or [C, H, W], got {:?}",
                    other
                )));
            }
        };
        let host = ctx.to_host_f32(latent)?;
        let rgb = self.render_chw_f32(&host, c, h, w)?;
        Ok((w as u32, h as u32, rgb))
    }
}
