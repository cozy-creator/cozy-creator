//! Pure-Rust HiDiffusion (**RAU-Net** + **MSW-MSA**) for high-resolution SDXL generation
//! (2–8 MP across aspect ratios and 16 MP at 1:1 without subject duplication), authored cleanly
//! on `strassen::author::Net` (`#![forbid(unsafe_code)]`).
//!
//! Matches `hidiffusion-0.1.10` + `packages/sdxl`:
//! - **RAU-Net** (Resolution-Aware U-Net): dynamically adjusts `down_blocks.1` / `up_blocks.0` /
//!   `up_blocks.1` spatial scales during early structure-forming denoising steps using two regimes:
//!   - Regime A (2K / non-square 2–8 MP, `h0 < 512 || w0 < 512`):
//!     - `[0, floor(8/50 * T))`: `stride4_down1` (`Conv2d(k=3, stride=4, pad=2, dilation=2)` realized
//!       bit-exact via zero-interleaved 5×5 dilated kernel weights)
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

use strassen::author::{AuthorError, AuthorResult, Net, Value};
use strassen::exec::{AttentionMask, AttentionParams};

use crate::repeat_axis;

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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HiDiffusionStep {
    pub config: HiDiffusionConfig,
    pub step_idx: usize,
    pub total_steps: usize,
    pub seed: u64,
}

/// Resolution-Aware U-Net mode active for a single denoising step.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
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

/// Exact `AvgPool2d(kernel_size=2, stride=2, ceil_mode=True, count_include_pad=False)` on an NCHW
/// `[B, C, H, W]` `strassen::author::Value`, expressed purely with equal-shape `reshape`, `slice`,
/// `add`, `scale`, and `concat` (100% inside `cuda_bind.rs` — zero `Permute`, zero `Interpolate`).
pub(crate) fn avg_pool2d_2x2_ceil_nchw_net<'p>(
    net: &Net<'p>,
    x: Value<'p>,
) -> AuthorResult<Value<'p>> {
    let desc = net.desc(x)?;
    if desc.shape.len() != 4 {
        return Err(AuthorError::InvalidShape {
            op: "avg_pool2d_2x2_ceil_nchw".to_owned(),
            detail: format!("expected 4D NCHW [B, C, H, W], got {:?}", desc.shape),
        });
    }
    let [b, c, h, w] = [desc.shape[0], desc.shape[1], desc.shape[2], desc.shape[3]];
    if b == 0 || c == 0 || h == 0 || w == 0 {
        return Err(AuthorError::InvalidShape {
            op: "avg_pool2d_2x2_ceil_nchw".to_owned(),
            detail: format!("requires positive dims, got [{b}, {c}, {h}, {w}]"),
        });
    }

    // 1. Pool along height (axis 2): exact pairs averaged by 0.5, odd trailing row kept as-is.
    let y = if h == 1 {
        x
    } else {
        let even_h = (h / 2) * 2;
        let pairs_h = h / 2;
        let main_h = if even_h == h {
            x
        } else {
            net.slice(x, 2, 0, even_h)?
        };
        let r_h = net.reshape(main_h, [b, c, pairs_h, 2, w])?;
        let r0 = net.slice(r_h, 3, 0, 1)?;
        let r1 = net.slice(r_h, 3, 1, 1)?;
        let avg_h = net.scale(net.add(r0, r1)?, 0.5)?;
        let avg_h = net.reshape(avg_h, [b, c, pairs_h, w])?;
        if even_h < h {
            let tail = net.slice(x, 2, even_h, 1)?;
            net.concat(&[avg_h, tail], 2)?
        } else {
            avg_h
        }
    };

    // 2. Pool along width (axis 3): exact pairs averaged by 0.5, odd trailing col kept as-is.
    let out_h = h.div_ceil(2);
    if w == 1 {
        return Ok(y);
    }
    let even_w = (w / 2) * 2;
    let pairs_w = w / 2;
    let main_w = if even_w == w {
        y
    } else {
        net.slice(y, 3, 0, even_w)?
    };
    let r_w = net.reshape(main_w, [b, c, out_h, pairs_w, 2])?;
    let c0 = net.slice(r_w, 4, 0, 1)?;
    let c1 = net.slice(r_w, 4, 1, 1)?;
    let avg_w = net.scale(net.add(c0, c1)?, 0.5)?;
    let avg_w = net.reshape(avg_w, [b, c, out_h, pairs_w])?;
    if even_w < w {
        let tail = net.slice(y, 3, even_w, 1)?;
        net.concat(&[avg_w, tail], 3)
    } else {
        Ok(avg_w)
    }
}

/// 2D nearest-neighbor upsampling on an NCHW `[B, C, H, W]` `strassen::author::Value` to exact
/// `(out_h, out_w)`.
///
/// Uses pure `reshape` + `repeat_axis` whenever `out_h % h == 0` and `out_w % w == 0` (exact
/// nearest-neighbor, 100% inside `cuda_bind.rs` for all standard 2× and 4× RAU-Net grids), falling
/// back cleanly to `net.interpolate_2d_bilinear` for non-divisible 32-pixel grids.
pub(crate) fn upsample_nearest_to_hw_nchw_net<'p>(
    net: &Net<'p>,
    x: Value<'p>,
    out_h: usize,
    out_w: usize,
) -> AuthorResult<Value<'p>> {
    let desc = net.desc(x)?;
    if desc.shape.len() != 4 {
        return Err(AuthorError::InvalidShape {
            op: "upsample_nearest_to_hw_nchw".to_owned(),
            detail: format!("expected 4D NCHW [B, C, H, W], got {:?}", desc.shape),
        });
    }
    let [b, c, h, w] = [desc.shape[0], desc.shape[1], desc.shape[2], desc.shape[3]];
    if b == 0 || c == 0 || h == 0 || w == 0 || out_h == 0 || out_w == 0 {
        return Err(AuthorError::InvalidShape {
            op: "upsample_nearest_to_hw_nchw".to_owned(),
            detail: format!("requires positive dims, got [{b}, {c}, {h}, {w}] -> ({out_h}, {out_w})"),
        });
    }
    if h == out_h && w == out_w {
        return Ok(x);
    }
    if out_h.is_multiple_of(h) && out_w.is_multiple_of(w) {
        let sy = out_h / h;
        let sx = out_w / w;
        let r = net.reshape(x, [b, c, h, 1, w, 1])?;
        let r = repeat_axis(net, r, 3, sy)?;
        let r = repeat_axis(net, r, 5, sx)?;
        return net.reshape(r, [b, c, out_h, out_w]);
    }
    net.interpolate_2d_bilinear(x, out_h, out_w, false)
}

/// Cyclic roll along `axis` by `shift` elements in the negative direction (matching `torch.roll`
/// with `-shift` when `forward == true`, or `+shift` when `forward == false`).
fn cyclic_roll_axis<'p>(
    net: &Net<'p>,
    x: Value<'p>,
    axis: usize,
    shift: usize,
    reverse: bool,
) -> AuthorResult<Value<'p>> {
    let len = net.shape(x)?[axis];
    if len <= 1 || shift.is_multiple_of(len) {
        return Ok(x);
    }
    let s = shift % len;
    let split = if reverse { len - s } else { s };
    let head = net.slice(x, axis, 0, split)?;
    let tail = net.slice(x, axis, split, len - split)?;
    net.concat(&[tail, head], axis)
}

/// Pure `strassen::author::Net` HiDiffusion **MSW-MSA** (2×2 shifted window multi-head
/// self-attention) on `[B, H * W, C]` tokens.
///
/// - For even `(h_in, w_in)` (always true on SDXL's 64-pixel grid for `Normal` and `Stride4Only`,
///   and all 2048/4096 `PoolOnly` grids): stays 100% inside `slice`, `concat`, `reshape`,
///   `linear`, and `attention(Dense)` (ZERO `Permute`, ZERO `Interpolate`!).
/// - For odd `(h_in, w_in)`: edge-replicates the trailing row/col to `(hp, wp) = (2*win_h, 2*win_w)`
///   before windowing and slices back to `(h_in, w_in)` afterwards (also ZERO `Permute`/`Interpolate`!).
#[allow(clippy::too_many_arguments)]
pub(crate) fn msw_msa_self_attn_net<'p>(
    attn1: &Net<'p>,
    n: Value<'p>,
    batch: usize,
    h_in: usize,
    w_in: usize,
    heads: usize,
    head_dim: usize,
    shift_h: usize,
    shift_w: usize,
) -> AuthorResult<Value<'p>> {
    let c = heads * head_dim;
    let win_h = h_in.div_ceil(2);
    let win_w = w_in.div_ceil(2);
    let hp = win_h * 2;
    let wp = win_w * 2;

    // Reshape [B, H*W, C] -> [B, H, W, C], edge-pad odd dims to [B, 2*win_h, 2*win_w, C].
    let mut grid = attn1.reshape(n, [batch, h_in, w_in, c])?;
    if hp > h_in {
        let last_row = attn1.slice(grid, 1, h_in - 1, 1)?;
        grid = attn1.concat(&[grid, last_row], 1)?;
    }
    if wp > w_in {
        let last_col = attn1.slice(grid, 2, w_in - 1, 1)?;
        grid = attn1.concat(&[grid, last_col], 2)?;
    }

    // Forward cyclic shift by (-shift_h, -shift_w) matching torch.roll(shifts=(-sh, -sw), dims=(1, 2)).
    grid = cyclic_roll_axis(attn1, grid, 1, shift_h, false)?;
    grid = cyclic_roll_axis(attn1, grid, 2, shift_w, false)?;

    // Partition into 4 windows along batch axis: [4*B, win_h*win_w, C].
    let top = attn1.slice(grid, 1, 0, win_h)?;
    let bot = attn1.slice(grid, 1, win_h, win_h)?;
    let w00 = attn1.reshape(attn1.slice(top, 2, 0, win_w)?, [batch, win_h * win_w, c])?;
    let w01 = attn1.reshape(attn1.slice(top, 2, win_w, win_w)?, [batch, win_h * win_w, c])?;
    let w10 = attn1.reshape(attn1.slice(bot, 2, 0, win_w)?, [batch, win_h * win_w, c])?;
    let w11 = attn1.reshape(attn1.slice(bot, 2, win_w, win_w)?, [batch, win_h * win_w, c])?;
    let win_in = attn1.concat(&[w00, w01, w10, w11], 0)?; // [4*B, win_h*win_w, C]

    let win_batch = batch * 4;
    let win_tokens = win_h * win_w;
    let q = attn1.reshape(attn1.linear("to_q", win_in, c)?, [win_batch, win_tokens, heads, head_dim])?;
    let k = attn1.reshape(attn1.linear("to_k", win_in, c)?, [win_batch, win_tokens, heads, head_dim])?;
    let v = attn1.reshape(attn1.linear("to_v", win_in, c)?, [win_batch, win_tokens, heads, head_dim])?;
    let ao = attn1.attention(
        q,
        k,
        v,
        AttentionParams {
            heads,
            kv_heads: heads,
            head_dim,
            mask: AttentionMask::Dense,
            scale: None,
        },
    )?;
    let ao_flat = attn1.reshape(ao, [win_batch, win_tokens, c])?;
    let proj_win = attn1.sub("to_out").linear_bias("0", ao_flat, c)?; // [4*B, win_tokens, C]

    // Unpartition 4 windows back to [B, hp, wp, C].
    let u00 = attn1.reshape(attn1.slice(proj_win, 0, 0, batch)?, [batch, win_h, win_w, c])?;
    let u01 = attn1.reshape(attn1.slice(proj_win, 0, batch, batch)?, [batch, win_h, win_w, c])?;
    let u10 = attn1.reshape(attn1.slice(proj_win, 0, 2 * batch, batch)?, [batch, win_h, win_w, c])?;
    let u11 = attn1.reshape(attn1.slice(proj_win, 0, 3 * batch, batch)?, [batch, win_h, win_w, c])?;
    let u_top = attn1.concat(&[u00, u01], 2)?;
    let u_bot = attn1.concat(&[u10, u11], 2)?;
    let mut unpart = attn1.concat(&[u_top, u_bot], 1)?;

    // Reverse cyclic shift by (+shift_h, +shift_w).
    unpart = cyclic_roll_axis(attn1, unpart, 1, shift_h, true)?;
    unpart = cyclic_roll_axis(attn1, unpart, 2, shift_w, true)?;

    // Crop back to original [B, h_in, w_in, C] -> [B, h_in*w_in, C].
    if hp > h_in {
        unpart = attn1.slice(unpart, 1, 0, h_in)?;
    }
    if wp > w_in {
        unpart = attn1.slice(unpart, 2, 0, w_in)?;
    }
    attn1.reshape(unpart, [batch, h_in * w_in, c])
}

/// Host FP32 2D bicubic resampling on an NCHW `[B, C, H, W]` buffer (used at the single
/// `Up1Stage1` RAU-Net `pool_down1` upsample boundary).
pub(crate) fn bicubic_upsample_nchw_f32(
    src: &[f32],
    batch: usize,
    channels: usize,
    h: usize,
    w: usize,
    out_h: usize,
    out_w: usize,
) -> crate::Result<Vec<f32>> {
    if h == out_h && w == out_w {
        return Ok(src.to_vec());
    }
    let plane_in = h * w;
    let plane_out = out_h * out_w;
    let mut out = vec![0.0_f32; batch * channels * plane_out];
    for bi in 0..batch {
        // Interleave [C, H, W] -> [H, W, C], resize bicubic, de-interleave -> [C, out_h, out_w].
        let mut hwc = vec![0.0_f32; plane_in * channels];
        let b_in = bi * channels * plane_in;
        for ci in 0..channels {
            let src_c = &src[b_in + ci * plane_in..b_in + (ci + 1) * plane_in];
            for (p, &v) in src_c.iter().enumerate() {
                hwc[p * channels + ci] = v;
            }
        }
        let resized = strassen_media::resize::resize_bicubic_interleaved_f32(
            &hwc, w, h, out_w, out_h, channels,
        )?;
        let b_out = bi * channels * plane_out;
        for ci in 0..channels {
            let dst_c = &mut out[b_out + ci * plane_out..b_out + (ci + 1) * plane_out];
            for p in 0..plane_out {
                dst_c[p] = resized[p * channels + ci];
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use strassen::DType;
    use strassen::author::{MemoryWeightResolver, Net, compile_plan_for};
    use strassen::engine::Engine;
    use strassen::exec::{CudaExecBackend, HardwareBudget, OomStepDownRunner, TensorDesc};
    use strassen::SmArch;

    use super::*;

    #[test]
    fn raunet_mode_30_step_tables_match_hidiffusion_2k_and_4k_regimes() {
        // Regime A (2048×2048 -> h0=256, w0=256; 30 steps):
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
    fn avg_pool2d_2x2_ceil_nchw_matches_exact_cpu_reference_even_and_odd() {
        let mut backend = CudaExecBackend::new(Engine::cpu(SmArch::Sm89));
        let budget = HardwareBudget {
            usable_vram_bytes: 256 * 1024 * 1024,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
        let resolver = MemoryWeightResolver::new();

        for (h, w) in [(4usize, 4usize), (8, 6), (5, 5), (3, 7)] {
            let b = 2usize;
            let c = 3usize;
            let mut input = Vec::with_capacity(b * c * h * w);
            for bi in 0..b {
                for ci in 0..c {
                    for y in 0..h {
                        for x in 0..w {
                            input.push(((bi * 100 + y * 11 + x * 3 + ci) as f32) * 0.25 - 2.0);
                        }
                    }
                }
            }
            let x_desc = TensorDesc::contiguous(vec![b, c, h, w], DType::F32);
            let graph = Net::record(&[("x", x_desc)], &resolver, |net, xs| {
                avg_pool2d_2x2_ceil_nchw_net(net, xs[0])
            })
            .unwrap();
            let ladder = compile_plan_for(&graph, &backend, &budget).unwrap();
            let mut inputs = BTreeMap::new();
            inputs.insert(
                graph.inputs[0],
                crate::encode_f32_slice(&input, DType::F32),
            );
            let (res, _) = OomStepDownRunner::run(&graph, &ladder, &mut backend, &inputs).unwrap();
            let actual = crate::decode_f32_slice(&res.outputs[&graph.outputs[0]], DType::F32).unwrap();

            let out_h = h.div_ceil(2);
            let out_w = w.div_ceil(2);
            assert_eq!(actual.len(), b * c * out_h * out_w);

            // Exact PyTorch AvgPool2d(kernel_size=2, stride=2, ceil_mode=True, count_include_pad=False).
            for bi in 0..b {
                for ci in 0..c {
                    for oy in 0..out_h {
                        for ox in 0..out_w {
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
                                    sum += f64::from(input[((bi * c + ci) * h + iy) * w + ix]);
                                    cnt += 1;
                                }
                            }
                            let expected = (sum / (cnt as f64)) as f32;
                            let got = actual[((bi * c + ci) * out_h + oy) * out_w + ox];
                            assert!(
                                (got - expected).abs() < 1e-5,
                                "({h}x{w}) [{bi},{ci},{oy},{ox}]: got={got}, expected={expected}"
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
        for (bucket, &cnt) in counts.iter().enumerate() {
            assert!(
                (60..=140).contains(&cnt),
                "bucket {bucket} count {cnt} out of expected uniform range (counts={counts:?})"
            );
        }
    }
}
