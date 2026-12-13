//! Pure-Rust HiDiffusion (**RAU-Net** + **MSW-MSA**) for high-resolution SDXL generation
//! (2–8 MP across aspect ratios and 16 MP at 1:1 without subject duplication).
//!
//! Matches `hidiffusion-0.1.10` + `packages/sdxl`:
//! - **RAU-Net** (Resolution-Aware U-Net): dynamically adjusts `down_blocks.1` / `up_blocks.0` /
//!   `up_blocks.1` spatial scales during early structure-forming denoising steps using two regimes:
//!   - Regime A (2K / non-square 2–8 MP, `h0 < 512 || w0 < 512`):
//!     - `[0, floor(8/50 * T))`: `stride4_down1` (`Conv2d(k=3, stride=4, pad=2, dilation=2)`)
//!     - `[floor(8/50 * T), floor(0.4 * T))`: `pool_down1` (`AvgPool2d(2, ceil_mode=True)` + bicubic upsample)
//!     - `[floor(0.4 * T), T)`: normal UNet resolution
//!   - Regime B (4K 4096×4096, `h0 >= 512 && w0 >= 512`):
//!     - `[0, floor(0.3 * T))`: `pool_down1 && stride4_down1` (combined 8× downsample before `down_blocks.2`)
//!     - `[floor(0.3 * T), floor(0.7 * T))`: `pool_down1`
//!     - `[floor(0.7 * T), T)`: normal UNet resolution
//! - **MSW-MSA** (Modified Shifted Window Multi-Head Self-Attention): applied to `down_blocks.1`
//!   and `up_blocks.1` self-attention blocks with `2×2` window grids (`win_h = ceil(h/2)`,
//!   `win_w = ceil(w/2)`) and deterministic 4-bucket quarter-window cyclic shifts.
//!
//! **Owner decision (2026-12-13):** Restored HiDiffusion in zero-Python Rust SDXL, superseding the
//! 2026-12-07 HiDiffusion retirement while keeping FaceID / FaceLoRA retired.

use strassen::ctx::StepCtx;
use strassen::nn;
use strassen::v1::tensor::{Layout, Tensor};

/// Megapixel area threshold (`1.5 MiP`) above which SDXL automatically enables HiDiffusion.
pub const SDXL_HIDIFFUSION_NATIVE_MEGAPIXELS: f64 = 1.5;

/// Pixel count threshold (`1.5 * 1024² = 1_572_864`) above which SDXL automatically enables
/// HiDiffusion.
pub const SDXL_HIDIFFUSION_NATIVE_PIXELS: u64 = 1_572_864;

/// Default denoising step count when HiDiffusion is active (matches `hidiffusion-0.1.10`).
pub const SDXL_HIDIFFUSION_DEFAULT_STEPS: usize = 30;

/// Default CFG guidance scale when HiDiffusion is active (matches `hidiffusion-0.1.10`).
pub const SDXL_HIDIFFUSION_DEFAULT_GUIDANCE: f32 = 7.5;

/// Negative prompt appended when HiDiffusion is active (matches `hidiffusion-0.1.10`).
pub const SDXL_HIDIFFUSION_NEGATIVE: &str =
    "blurry, ugly, duplicate, poorly drawn face, deformed, mosaic, artifacts, bad limbs";

/// Toggle switches for SDXL HiDiffusion sub-components.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HiDiffusionConfig {
    /// Enable Resolution-Aware U-Net (`down_blocks.1` / `up_blocks.0` / `up_blocks.1`).
    pub apply_raunet: bool,
    /// Enable Modified Shifted Window Self-Attention (`down_blocks.1` and `up_blocks.1`).
    pub apply_window_attn: bool,
}

impl Default for HiDiffusionConfig {
    fn default() -> Self {
        Self {
            apply_raunet: true,
            apply_window_attn: true,
        }
    }
}

/// Per-step HiDiffusion execution context threaded into [`crate::SdxlUnet`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HiDiffusionStep {
    pub config: HiDiffusionConfig,
    pub step_idx: usize,
    pub total_steps: usize,
    pub seed: u64,
}

/// Resolution-Aware U-Net mode active for a single denoising step.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RaunetMode {
    /// Apply `2×2` ceil-mode average pooling after `down_blocks.1.attentions.0` and matching
    /// bicubic upsampling after `up_blocks.1.attentions.1`.
    pub pool_down1: bool,
    /// Replace `down_blocks.1.downsamplers.0` with dilated stride-4 convolution
    /// (`stride = (4, 4), padding = (2, 2), dilation = (2, 2)`).
    pub stride4_down1: bool,
}

impl RaunetMode {
    /// Compute the exact `hidiffusion-0.1.10` SDXL RAU-Net schedule for latent spatial size
    /// `(h0, w0)` at `step_idx` of `total_steps`.
    pub fn for_sdxl(h0: usize, w0: usize, step_idx: usize, total_steps: usize) -> Self {
        if total_steps == 0 {
            return Self::default();
        }
        if h0 >= 512 && w0 >= 512 {
            // Regime B: 4K (4096×4096) — combined 8× downsample early, then pool-only until 70%.
            let t1 = ((total_steps as f64) * 0.7) as usize;
            let t2 = ((total_steps as f64) * 0.3) as usize;
            Self {
                pool_down1: step_idx < t1,
                stride4_down1: step_idx < t2,
            }
        } else {
            // Regime A: 2K / non-square 2–8 MP — stride-4 only for first 16%, pool-only up to 40%.
            let t1_start = ((8.0 / 50.0) * (total_steps as f64)) as usize;
            let t1_end = ((total_steps as f64) * 0.4) as usize;
            Self {
                pool_down1: step_idx >= t1_start && step_idx < t1_end,
                stride4_down1: step_idx < t1_start,
            }
        }
    }
}

/// Deterministic 4-bucket quarter-window cyclic shift `(shift_h, shift_w)` for MSW-MSA.
///
/// Uses splitmix64 on `(seed, step_idx, window_idx)` to select uniformly among the 4 quarter-window
/// shifts `{0, 1/4, 2/4, 3/4}` of `(win_h, win_w)`.
pub fn msw_msa_shift(
    seed: u64,
    step_idx: usize,
    window_idx: usize,
    win_h: usize,
    win_w: usize,
) -> (usize, usize) {
    let mut z = seed
        .wrapping_mul(1_000_003)
        .wrapping_add((step_idx as u64).wrapping_mul(1_009))
        .wrapping_add(window_idx as u64)
        .wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    let h = z ^ (z >> 31);
    let bucket = (h >> 62) as usize;
    match bucket {
        0 => (0, 0),
        1 => (win_h / 4, win_w / 4),
        2 => ((win_h / 4) * 2, (win_w / 4) * 2),
        _ => ((win_h / 4) * 3, (win_w / 4) * 3),
    }
}

/// Exact `AvgPool2d(kernel_size=2, stride=2, ceil_mode=True, count_include_pad=False)` on an NHWC
/// `[B, H, W, C]` tensor, implemented purely on Strassen NCHW bilinear interpolation after
/// edge-replicating any odd spatial boundary.
pub fn avg_pool2d_2x2_ceil_nhwc(ctx: &StepCtx, x_nhwc: &Tensor) -> strassen::Result<Tensor> {
    x_nhwc.validate_live()?;
    if x_nhwc.ndim() != 4 {
        return Err(strassen::Error::Config(format!(
            "avg_pool2d_2x2_ceil_nhwc expects 4D NHWC [B, H, W, C], got {:?}",
            x_nhwc.shape()
        )));
    }
    let [b, h, w, c] = [
        x_nhwc.dim(0)?,
        x_nhwc.dim(1)?,
        x_nhwc.dim(2)?,
        x_nhwc.dim(3)?,
    ];
    if b == 0 || h == 0 || w == 0 || c == 0 {
        return Err(strassen::Error::Config(format!(
            "avg_pool2d_2x2_ceil_nhwc requires positive dims, got [{b}, {h}, {w}, {c}]"
        )));
    }
    let out_h = h.div_ceil(2);
    let out_w = w.div_ceil(2);
    let x_in = if x_nhwc.layout() == Layout::Nhwc {
        x_nhwc.clone()
    } else {
        x_nhwc.clone().with_layout(Layout::Nhwc)
    };
    ctx.scoped_out([b, out_h, out_w, c], x_in.dtype(), |s, out| {
        let mut x_nchw = x_in.to_layout(s, Layout::Nchw)?;
        if !h.is_multiple_of(2) {
            let last_row = x_nchw.narrow(2, h - 1, 1)?;
            x_nchw = Tensor::cat(s, &[&x_nchw, &last_row], 2)?.with_layout(Layout::Nchw);
        }
        if !w.is_multiple_of(2) {
            let last_col = x_nchw.narrow(3, w - 1, 1)?;
            x_nchw = Tensor::cat(s, &[&x_nchw, &last_col], 3)?.with_layout(Layout::Nchw);
        }
        let pooled_nchw = nn::interpolate_2d_bilinear(s, &x_nchw, out_h, out_w, false)?;
        let pooled_nhwc = pooled_nchw.to_layout(s, Layout::Nhwc)?;
        nn::copy_into(s, &pooled_nhwc, out)
    })
    .map(|t| t.with_layout(Layout::Nhwc))
}

/// 2D bicubic spatial resampling (`align_corners = false`) on an NHWC `[B, H, W, C]` tensor.
pub fn bicubic_upsample_nhwc(
    ctx: &StepCtx,
    x_nhwc: &Tensor,
    out_h: usize,
    out_w: usize,
) -> strassen::Result<Tensor> {
    x_nhwc.validate_live()?;
    if x_nhwc.ndim() != 4 {
        return Err(strassen::Error::Config(format!(
            "bicubic_upsample_nhwc expects 4D NHWC [B, H, W, C], got {:?}",
            x_nhwc.shape()
        )));
    }
    let [b, h, w, c] = [
        x_nhwc.dim(0)?,
        x_nhwc.dim(1)?,
        x_nhwc.dim(2)?,
        x_nhwc.dim(3)?,
    ];
    if b == 0 || h == 0 || w == 0 || c == 0 || out_h == 0 || out_w == 0 {
        return Err(strassen::Error::Config(format!(
            "bicubic_upsample_nhwc requires positive dims, got [{b}, {h}, {w}, {c}] -> ({out_h}, {out_w})"
        )));
    }
    let x_in = if x_nhwc.layout() == Layout::Nhwc {
        x_nhwc.clone()
    } else {
        x_nhwc.clone().with_layout(Layout::Nhwc)
    };
    if h == out_h && w == out_w {
        return Ok(nn::contiguous(ctx, &x_in)?.with_layout(Layout::Nhwc));
    }
    ctx.scoped_out([b, out_h, out_w, c], x_in.dtype(), |s, out| {
        let x_nchw = x_in.to_layout(s, Layout::Nchw)?;
        let up_nchw = nn::interpolate_2d_bicubic(s, &x_nchw, out_h, out_w, false)?;
        let up_nhwc = up_nchw.to_layout(s, Layout::Nhwc)?;
        nn::copy_into(s, &up_nhwc, out)
    })
    .map(|t| t.with_layout(Layout::Nhwc))
}

/// 2D nearest-neighbor upsampling on an NHWC `[B, H, W, C]` tensor to exact `(out_h, out_w)`.
///
/// Uses the fast exact [`nn::upsample_nearest_2d_hw`] kernel whenever `out_h % h == 0` and
/// `out_w % w == 0` (always true on SDXL's 64-pixel grid for both 2× and 4× RAU-Net upsamples),
/// falling back cleanly to [`nn::interpolate_2d_bilinear`] for non-divisible 32-pixel grids.
pub fn upsample_nearest_to_hw_nhwc(
    ctx: &StepCtx,
    x_nhwc: &Tensor,
    out_h: usize,
    out_w: usize,
) -> strassen::Result<Tensor> {
    x_nhwc.validate_live()?;
    if x_nhwc.ndim() != 4 {
        return Err(strassen::Error::Config(format!(
            "upsample_nearest_to_hw_nhwc expects 4D NHWC [B, H, W, C], got {:?}",
            x_nhwc.shape()
        )));
    }
    let [b, h, w, c] = [
        x_nhwc.dim(0)?,
        x_nhwc.dim(1)?,
        x_nhwc.dim(2)?,
        x_nhwc.dim(3)?,
    ];
    if b == 0 || h == 0 || w == 0 || c == 0 || out_h == 0 || out_w == 0 {
        return Err(strassen::Error::Config(format!(
            "upsample_nearest_to_hw_nhwc requires positive dims, got [{b}, {h}, {w}, {c}] -> ({out_h}, {out_w})"
        )));
    }
    let x_in = if x_nhwc.layout() == Layout::Nhwc {
        x_nhwc.clone()
    } else {
        x_nhwc.clone().with_layout(Layout::Nhwc)
    };
    if h == out_h && w == out_w {
        return Ok(nn::contiguous(ctx, &x_in)?.with_layout(Layout::Nhwc));
    }
    if out_h.is_multiple_of(h) && out_w.is_multiple_of(w) {
        return nn::upsample_nearest_2d_hw(ctx, &x_in, out_h / h, out_w / w);
    }
    ctx.scoped_out([b, out_h, out_w, c], x_in.dtype(), |s, out| {
        let x_nchw = x_in.to_layout(s, Layout::Nchw)?;
        let up_nchw = nn::interpolate_2d_bilinear(s, &x_nchw, out_h, out_w, false)?;
        let up_nhwc = up_nchw.to_layout(s, Layout::Nhwc)?;
        nn::copy_into(s, &up_nhwc, out)
    })
    .map(|t| t.with_layout(Layout::Nhwc))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raunet_mode_30_step_tables_match_hidiffusion_2k_and_4k_regimes() {
        // Regime A (2048×2048 -> h0=256, w0=256; 30 steps):
        // t1_start = floor(8/50 * 30) = floor(4.8) = 4
        // t1_end   = floor(0.4 * 30)  = 12
        // Steps 0..4: Stride4Only, Steps 4..12: PoolOnly, Steps 12..30: Normal.
        for step in 0..30 {
            let mode = RaunetMode::for_sdxl(256, 256, step, 30);
            if step < 4 {
                assert_eq!(
                    mode,
                    RaunetMode {
                        pool_down1: false,
                        stride4_down1: true,
                    },
                    "2K step {step} must be Stride4Only"
                );
            } else if step < 12 {
                assert_eq!(
                    mode,
                    RaunetMode {
                        pool_down1: true,
                        stride4_down1: false,
                    },
                    "2K step {step} must be PoolOnly"
                );
            } else {
                assert_eq!(
                    mode,
                    RaunetMode {
                        pool_down1: false,
                        stride4_down1: false,
                    },
                    "2K step {step} must be Normal"
                );
            }
        }

        // Non-square 4K-wide (h0=256, w0=512) stays in Regime A (requires BOTH h0>=512 && w0>=512 for Regime B).
        assert_eq!(
            RaunetMode::for_sdxl(256, 512, 0, 30),
            RaunetMode {
                pool_down1: false,
                stride4_down1: true,
            }
        );

        // Regime B (4096×4096 -> h0=512, w0=512; 30 steps):
        // t2 = floor(0.3 * 30) = 9
        // t1 = floor(0.7 * 30) = 21
        // Steps 0..9: PoolAndStride4, Steps 9..21: PoolOnly, Steps 21..30: Normal.
        for step in 0..30 {
            let mode = RaunetMode::for_sdxl(512, 512, step, 30);
            if step < 9 {
                assert_eq!(
                    mode,
                    RaunetMode {
                        pool_down1: true,
                        stride4_down1: true,
                    },
                    "4K step {step} must be PoolAndStride4"
                );
            } else if step < 21 {
                assert_eq!(
                    mode,
                    RaunetMode {
                        pool_down1: true,
                        stride4_down1: false,
                    },
                    "4K step {step} must be PoolOnly"
                );
            } else {
                assert_eq!(
                    mode,
                    RaunetMode {
                        pool_down1: false,
                        stride4_down1: false,
                    },
                    "4K step {step} must be Normal"
                );
            }
        }

        // Zero total_steps gracefully returns Normal.
        assert_eq!(RaunetMode::for_sdxl(512, 512, 0, 0), RaunetMode::default());
    }

    #[test]
    fn avg_pool2d_2x2_ceil_nhwc_matches_exact_cpu_reference_even_and_odd() {
        let ctx = StepCtx::new(2 * 1024 * 1024);

        for (h, w) in [(4usize, 4usize), (8, 6), (5, 5), (3, 7)] {
            ctx.begin_step();
            let b = 2usize;
            let c = 3usize;
            let mut input = Vec::with_capacity(b * h * w * c);
            for bi in 0..b {
                for y in 0..h {
                    for x in 0..w {
                        for ci in 0..c {
                            input.push(((bi * 100 + y * 11 + x * 3 + ci) as f32) * 0.25 - 2.0);
                        }
                    }
                }
            }

            let t_in = ctx
                .from_host_f32(&input, [b, h, w, c])
                .unwrap()
                .with_layout(Layout::Nhwc);
            let pooled = avg_pool2d_2x2_ceil_nhwc(&ctx, &t_in).unwrap();
            let out_h = h.div_ceil(2);
            let out_w = w.div_ceil(2);
            assert_eq!(pooled.shape(), &[b, out_h, out_w, c]);
            assert_eq!(pooled.layout(), Layout::Nhwc);
            let actual = ctx.to_host_f32(&pooled).unwrap();

            // Exact PyTorch AvgPool2d(kernel_size=2, stride=2, ceil_mode=True, count_include_pad=False).
            for bi in 0..b {
                for oy in 0..out_h {
                    for ox in 0..out_w {
                        for ci in 0..c {
                            let mut sum = 0.0f64;
                            let mut cnt = 0usize;
                            for dy in 0..2 {
                                let iy = oy * 2 + dy;
                                if iy >= h {
                                    continue;
                                }
                                for dx in 0..2 {
                                    let ix = ox * 2 + dx;
                                    if ix >= w {
                                        continue;
                                    }
                                    sum += f64::from(input[((bi * h + iy) * w + ix) * c + ci]);
                                    cnt += 1;
                                }
                            }
                            let expected = (sum / (cnt as f64)) as f32;
                            let got = actual[((bi * out_h + oy) * out_w + ox) * c + ci];
                            assert!(
                                (got - expected).abs() < 1e-5,
                                "({h}x{w}) [{bi},{oy},{ox},{ci}]: got={got}, expected={expected}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn msw_msa_shift_is_deterministic_and_uniform_across_four_buckets() {
        let win_h = 64usize;
        let win_w = 48usize;
        let a = msw_msa_shift(42, 7, 3, win_h, win_w);
        let b = msw_msa_shift(42, 7, 3, win_h, win_w);
        assert_eq!(a, b);

        let expected_shifts = [(0, 0), (16, 12), (32, 24), (48, 36)];
        let mut counts = [0usize; 4];
        for step in 0..40 {
            for win_idx in 0..10 {
                let s = msw_msa_shift(12345, step, win_idx, win_h, win_w);
                let bucket = expected_shifts
                    .iter()
                    .position(|&e| e == s)
                    .expect("shift must belong to one of the 4 quarter-window buckets");
                counts[bucket] += 1;
            }
        }
        // Out of 400 samples, each of the 4 buckets should be well represented (~100 each).
        for (bucket, &cnt) in counts.iter().enumerate() {
            assert!(
                (60..=140).contains(&cnt),
                "bucket {bucket} count {cnt} out of expected uniform range (counts={counts:?})"
            );
        }
    }
}
