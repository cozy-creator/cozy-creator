//! End-to-end streaming RelayVSR video super-resolution pipeline (`1080p` / `1440p` / `2160p`).
//!
//! Mirrors `packages/relayvsr/relayvsr/{__init__,model}.py`:
//! - Edge-replicate pads each low-resolution RGB8 frame to a multiple of [`FRAME_STRIDE`] (`8`),
//! - Generates one `WanVSR` keyframe latent every `window_size - 1` frames (`window_size = 16`
//!   default) while updating the 4-keyframe unrotated [`KvRingCache`],
//! - Primes each endpoint keyframe latent through [`FlashVsr::condition`],
//! - Streams every frame in the window through [`FlashVsr::decode`] with 1-frame [`FlashHistory`]
//!   (re-decoding each subsequent window's start frame solely to seed `FlashHistory` without
//!   duplicating it in the output stream),
//! - Crops 4× output back to source extent, scales (`area` downscale or `bicubic` upscale) to
//!   `fitted`, and centers onto the target `canvas` (`1080p` / `1440p` / `2160p`).

use std::sync::OnceLock;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use strassen::diffusion::{bf16_bits_to_f32, f32_to_bf16_bits};
use strassen::ctx::StepCtx;
use strassen::nn;
use strassen::tensor::{DType, Layout, Tensor};
use strassen::weights::WeightLoader;
use strassen::{Error, Result};

use crate::attention::{persist_tensor, upload_f32_in_dtype};
use crate::config::{FLASH_ENCODER_SCALE, FRAME_STRIDE, FlashVsrConfig, RelayVsrConfig};
use crate::flash_vsr::{
    FlashCondition, FlashConditionCache, FlashDecodeCache, FlashHistory, FlashVsr,
};
use crate::wan_vsr::{KvRingCache, WanKeyframeCache, WanVsr};

/// CUDA VMM physical allocation granularity (`2 MiB`) for FlashVSR cache budgeting.
const FLASH_VMM_PAGE_BYTES: u64 = 2 * 1024 * 1024;
/// Threshold above which the persistent GPU memory pool allocates dedicated 2 MiB-aligned VMM ranges.
const FLASH_VMM_LARGE_ALLOC_THRESHOLD: u64 = 1024 * 1024;

#[inline]
fn align_flash_persistent_bytes(logical_bytes: u64) -> u64 {
    if logical_bytes > FLASH_VMM_LARGE_ALLOC_THRESHOLD {
        logical_bytes
            .div_ceil(FLASH_VMM_PAGE_BYTES)
            .saturating_mul(FLASH_VMM_PAGE_BYTES)
    } else {
        logical_bytes
    }
}

/// Estimated persistent GPU VRAM bytes retained by [`FlashConditionCache`] and [`FlashDecodeCache`]
/// combined (excluding the two active `start_cond`/`end_cond` endpoints) for spatial latent grid
/// `(th, tw)`.
pub fn flash_caches_persistent_bytes(
    cfg: &FlashVsrConfig,
    batch: usize,
    th: usize,
    tw: usize,
    dtype: DType,
) -> u64 {
    let tokens = (th as u64).saturating_mul(tw as u64);
    let elem = dtype.byte_size() as u64;
    let x_phys = align_flash_persistent_bytes(
        (batch as u64)
            .saturating_mul(tokens)
            .saturating_mul(cfg.dim as u64)
            .saturating_mul(elem),
    );
    let kv_tensor_phys = align_flash_persistent_bytes(
        (batch as u64)
            .saturating_mul(tokens)
            .saturating_mul(cfg.kv_heads as u64)
            .saturating_mul(cfg.head_dim as u64)
            .saturating_mul(elem),
    );
    let kv_set = (cfg.depth as u64)
        .saturating_mul(2)
        .saturating_mul(kv_tensor_phys);
    // `FlashConditionCache`: 1x `x` + 1x `out_kv`.
    let cond_cache = x_phys.saturating_add(kv_set);
    // `FlashDecodeCache`:
    // - `hist_frames = 0`: `x` + `start_kv` + `end_kv` + (`hist_out_kv` if `history_frames > 0`)
    // - `hist_frames = 1` (when `history_frames > 0`): `x` + `start_kv` + `end_kv` + `hist_in_kv` + `hist_out_kv`
    let decode_cache = if cfg.history_frames > 0 {
        let h_mult = cfg.history_frames as u64;
        let state0 = x_phys.saturating_add(kv_set.saturating_mul(2 + h_mult));
        let state1 = x_phys.saturating_add(kv_set.saturating_mul(2 + 2 * h_mult));
        state0.saturating_add(state1)
    } else {
        x_phys.saturating_add(kv_set.saturating_mul(2))
    };
    cond_cache.saturating_add(decode_cache)
}

/// Whether `FlashConditionCache` and `FlashDecodeCache` (plus their CUDA `StepGraph`s) fit
/// comfortably within `vram_budget_bytes` (`<= budget / 4`).
///
/// Keeps full FlashVSR CUDA Graph acceleration enabled for `1344×768` on `24–32+ GiB` GPUs
/// (`2.69 GiB <= 6–8 GiB`), while disabling persistent FlashVSR caches on tight `6 GiB` caps
/// (`2.69 GiB > 1.5 GiB`) so eager `FlashVsr::condition` / `FlashVsr::decode` runs with `0 B`
/// persistent cache overhead.
pub fn should_use_flash_caches(
    cfg: &FlashVsrConfig,
    batch: usize,
    th: usize,
    tw: usize,
    dtype: DType,
    vram_budget_bytes: u64,
) -> bool {
    if vram_budget_bytes == 0 {
        return true;
    }
    flash_caches_persistent_bytes(cfg, batch, th, tw, dtype) <= vram_budget_bytes / 4
}

/// Minimum allowed streaming window size (`window_size >= 2`).
pub const MIN_WINDOW_SIZE: usize = 2;

/// Maximum allowed streaming window size (`window_size <= 64`).
pub const MAX_WINDOW_SIZE: usize = 64;

/// Default streaming window size (`16`, i.e. a keyframe every `15` frames).
pub const DEFAULT_WINDOW_SIZE: usize = 16;

/// Target output resolution preset matching `relayvsr::Resolution`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Resolution {
    /// `1920 × 1080` (`1080p`).
    #[serde(rename = "1080p")]
    Hd1080p,
    /// `2560 × 1440` (`1440p`).
    #[serde(rename = "1440p")]
    Qhd1440p,
    /// `3840 × 2160` (`2160p`).
    #[serde(rename = "2160p")]
    Uhd2160p,
}

impl Resolution {
    /// Convert to the shared [`strassen_media::ResolutionTier`].
    #[inline]
    pub const fn to_tier(self) -> strassen_media::ResolutionTier {
        match self {
            Self::Hd1080p => strassen_media::ResolutionTier::R1080p,
            Self::Qhd1440p => strassen_media::ResolutionTier::R1440p,
            Self::Uhd2160p => strassen_media::ResolutionTier::R2160p,
        }
    }

    /// Vertical canvas height in pixels (`1080`, `1440`, or `2160`).
    #[inline]
    pub const fn edge(self) -> usize {
        self.canvas_size().1
    }

    /// 16:9 canvas `(width, height)` in pixels.
    #[inline]
    pub const fn canvas_size(self) -> (usize, usize) {
        self.to_tier().canvas()
    }

    /// Canonical label (`"1080p"`, `"1440p"`, `"2160p"`).
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hd1080p => "1080p",
            Self::Qhd1440p => "1440p",
            Self::Uhd2160p => "2160p",
        }
    }
}

/// Optional letterbox/pillarbox aspect ratio canvas (`None` preserves source aspect ratio).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AspectRatio {
    #[serde(rename = "16:9")]
    Ratio16x9,
    /// Explicit target aspect ratio `(width_parts, height_parts)` (e.g. `9:16`, `1:1`, `4:3`).
    Custom(u32, u32),
}

/// Options controlling streaming RelayVSR upscaling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpscaleOptions {
    /// Target output resolution (`1080p`, `1440p`, or `2160p`).
    pub resolution: Resolution,
    /// Optional 16:9 letterbox canvas; `None` preserves source aspect ratio.
    pub aspect_ratio: Option<AspectRatio>,
    /// Keyframe stride + 1 (`2..=64`, default `16`).
    pub window_size: usize,
    /// Deterministic PRNG seed for `WanVSR` keyframe noise (default `42`).
    pub seed: u64,
}

impl Default for UpscaleOptions {
    fn default() -> Self {
        Self {
            resolution: Resolution::Hd1080p,
            aspect_ratio: None,
            window_size: DEFAULT_WINDOW_SIZE,
            seed: 42,
        }
    }
}

impl UpscaleOptions {
    /// Validate options upfront.
    pub fn validate(&self) -> Result<()> {
        if self.window_size < MIN_WINDOW_SIZE || self.window_size > MAX_WINDOW_SIZE {
            return Err(Error::Config(format!(
                "UpscaleOptions window_size {} must be in {MIN_WINDOW_SIZE}..={MAX_WINDOW_SIZE}",
                self.window_size
            )));
        }
        Ok(())
    }
}

/// Packed 8-bit RGB video frame (`height * width * 3` bytes, row-major HWC).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbFrame {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

impl RgbFrame {
    /// Construct a validated packed RGB8 frame (delegating validation to [`strassen_media::RgbImage`]).
    pub fn new(width: usize, height: usize, rgb: Vec<u8>) -> Result<Self> {
        let img = strassen_media::RgbImage::new(width, height, rgb)
            .map_err(|e| Error::Config(e.to_string()))?;
        Ok(Self {
            width: img.width,
            height: img.height,
            rgb: img.data,
        })
    }
}

/// Result of end-to-end [`RelayVsrPipeline::upscale_rgb_frames`].
#[derive(Debug, Clone)]
pub struct UpscaleResult {
    pub frames: Vec<RgbFrame>,
    pub warnings: Vec<String>,
    pub keyframes_generated: usize,
}

/// Compute `(fitted, canvas)` output dimensions `(width, height)` for a source frame fitted into
/// `resolution` (preserving aspect ratio when `aspect_ratio` is `None`, or letterboxing/pillarboxing
/// onto the requested target ratio canvas without stretching).
pub fn output_sizes(
    width: usize,
    height: usize,
    resolution: Resolution,
    aspect_ratio: Option<AspectRatio>,
) -> Result<((usize, usize), (usize, usize))> {
    if width == 0 || height == 0 {
        return Err(Error::Config(format!(
            "output_sizes requires positive dimensions, got ({width}, {height})"
        )));
    }
    let base_canvas = resolution.canvas_size();
    match aspect_ratio {
        None => {
            let (box_w, box_h) = if width >= height {
                base_canvas
            } else {
                (base_canvas.1, base_canvas.0)
            };
            let scale = (box_w as f64 / width as f64).min(box_h as f64 / height as f64);
            let fit_w = (2 * ((width as f64 * scale / 2.0).round() as usize)).max(2);
            let fit_h = (2 * ((height as f64 * scale / 2.0).round() as usize)).max(2);
            let fitted = (fit_w, fit_h);
            Ok((fitted, fitted))
        }
        Some(AspectRatio::Ratio16x9) => {
            let scale =
                (base_canvas.0 as f64 / width as f64).min(base_canvas.1 as f64 / height as f64);
            let fit_w = (2 * ((width as f64 * scale / 2.0).round() as usize))
                .max(2)
                .min(base_canvas.0);
            let fit_h = (2 * ((height as f64 * scale / 2.0).round() as usize))
                .max(2)
                .min(base_canvas.1);
            Ok(((fit_w, fit_h), base_canvas))
        }
        Some(AspectRatio::Custom(aw, ah)) => {
            if aw == 0 || ah == 0 {
                return Err(Error::Config(format!(
                    "output_sizes requires positive aspect ratio parts, got {aw}:{ah}"
                )));
            }
            let (box_w, box_h) = if aw >= ah {
                base_canvas
            } else {
                (base_canvas.1, base_canvas.0)
            };
            let c_scale = (box_w as f64 / f64::from(aw)).min(box_h as f64 / f64::from(ah));
            let cw = (2 * ((f64::from(aw) * c_scale / 2.0).round() as usize)).max(2);
            let ch = (2 * ((f64::from(ah) * c_scale / 2.0).round() as usize)).max(2);
            let scale = (cw as f64 / width as f64).min(ch as f64 / height as f64);
            let fit_w = (2 * ((width as f64 * scale / 2.0).round() as usize))
                .max(2)
                .min(cw);
            let fit_h = (2 * ((height as f64 * scale / 2.0).round() as usize))
                .max(2)
                .min(ch);
            Ok(((fit_w, fit_h), (cw, ch)))
        }
    }
}

/// 256-entry LUT mapping RGB8 `[0..=255]` -> `f32` normalized in `[-1.0, 1.0]` (`x / 127.5 - 1.0`).
fn rgb8_to_f32_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| std::array::from_fn(|v| (v as f32) / 127.5 - 1.0))
}

/// 256-entry LUT mapping RGB8 `[0..=255]` -> little-endian BF16 bytes normalized in `[-1.0, 1.0]`.
fn rgb8_to_bf16_lut() -> &'static [[u8; 2]; 256] {
    static LUT: OnceLock<[[u8; 2]; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        std::array::from_fn(|v| f32_to_bf16_bits((v as f32) / 127.5 - 1.0).to_le_bytes())
    })
}

/// 64 KiB LUT mapping every possible 16-bit BF16 pattern -> quantized RGB8 byte
/// `((bf16_bits_to_f32(bits) + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8`.
///
/// Sits hot in L1/L2 cache and is 100% bit-exact to the FP32 dequantize + clamp + round formula
/// for all 65,536 BF16 bit patterns (including `-0.0`, subnormals, `±inf`, and `NaN`).
fn bf16_to_rgb8_lut() -> &'static [u8; 65536] {
    static LUT: OnceLock<Box<[u8; 65536]>> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = vec![0u8; 65536];
        for (bits, slot) in table.iter_mut().enumerate() {
            let v = bf16_bits_to_f32(bits as u16);
            *slot = ((v + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8;
        }
        table
            .into_boxed_slice()
            .try_into()
            .expect("65536-byte BF16->RGB8 LUT")
    })
}

/// Edge-replicate pad an [`RgbFrame`] to multiples of [`FRAME_STRIDE`] (`8`) and normalize into
/// `[1, 3, h_pad, w_pad]` in `[-1.0, 1.0]` (`x / 127.5 - 1.0`).
///
/// Uses precomputed 256-entry LUTs and row-split edge replication (zero per-pixel division, zero
/// `.min()` branch in the interior loop, and direct BF16 byte packing when `dtype == DType::Bf16`
/// without allocating an intermediate `Vec<f32>`).
pub fn frame_rgb8_to_padded_tensor(
    ctx: &StepCtx,
    frame: &RgbFrame,
    dtype: DType,
) -> Result<Tensor> {
    let w = frame.width;
    let h = frame.height;
    if w == 0 || h == 0 {
        return Err(Error::Config(format!(
            "frame_rgb8_to_padded_tensor requires positive dimensions, got ({w}, {h})"
        )));
    }
    let expected_rgb = w
        .checked_mul(h)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| Error::Config("frame_rgb8_to_padded_tensor rgb byte length overflow".into()))?;
    if frame.rgb.len() != expected_rgb {
        return Err(Error::Config(format!(
            "frame_rgb8_to_padded_tensor rgb length {} != expected {expected_rgb} for {w}x{h}x3",
            frame.rgb.len()
        )));
    }
    let pad_w = (FRAME_STRIDE - (w % FRAME_STRIDE)) % FRAME_STRIDE;
    let pad_h = (FRAME_STRIDE - (h % FRAME_STRIDE)) % FRAME_STRIDE;
    let out_w = w
        .checked_add(pad_w)
        .ok_or_else(|| Error::Config("frame_rgb8_to_padded_tensor width overflow".into()))?;
    let out_h = h
        .checked_add(pad_h)
        .ok_or_else(|| Error::Config("frame_rgb8_to_padded_tensor height overflow".into()))?;
    let plane = out_h
        .checked_mul(out_w)
        .ok_or_else(|| Error::Config("frame_rgb8_to_padded_tensor area overflow".into()))?;
    let total = plane
        .checked_mul(3)
        .ok_or_else(|| Error::Config("frame_rgb8_to_padded_tensor numel overflow".into()))?;

    match dtype {
        DType::Bf16 => {
            let total_bytes = total
                .checked_mul(2)
                .ok_or_else(|| Error::Config("frame_rgb8_to_padded_tensor bf16 byte overflow".into()))?;
            let plane_bytes = plane * 2;
            let row_bytes = out_w * 2;
            let lut = rgb8_to_bf16_lut();
            let mut bytes = vec![0u8; total_bytes];
            let (r_plane, gb_planes) = bytes.split_at_mut(plane_bytes);
            let (g_plane, b_plane) = gb_planes.split_at_mut(plane_bytes);

            let src_row_bytes = w * 3;
            for y in 0..h {
                let src_row = &frame.rgb[y * src_row_bytes..(y + 1) * src_row_bytes];
                let dst_off = y * row_bytes;
                let r_row = &mut r_plane[dst_off..dst_off + row_bytes];
                let g_row = &mut g_plane[dst_off..dst_off + row_bytes];
                let b_row = &mut b_plane[dst_off..dst_off + row_bytes];

                for (x, px) in src_row.as_chunks::<3>().0.iter().enumerate() {
                    let o = x * 2;
                    let rb = lut[px[0] as usize];
                    let gb = lut[px[1] as usize];
                    let bb = lut[px[2] as usize];
                    r_row[o] = rb[0];
                    r_row[o + 1] = rb[1];
                    g_row[o] = gb[0];
                    g_row[o + 1] = gb[1];
                    b_row[o] = bb[0];
                    b_row[o + 1] = bb[1];
                }
                if pad_w > 0 {
                    let last = (w - 1) * 2;
                    let (rl, gl, bl) = (
                        [r_row[last], r_row[last + 1]],
                        [g_row[last], g_row[last + 1]],
                        [b_row[last], b_row[last + 1]],
                    );
                    for x in w..out_w {
                        let o = x * 2;
                        r_row[o] = rl[0];
                        r_row[o + 1] = rl[1];
                        g_row[o] = gl[0];
                        g_row[o + 1] = gl[1];
                        b_row[o] = bl[0];
                        b_row[o + 1] = bl[1];
                    }
                }
            }
            if pad_h > 0 {
                let last_off = (h - 1) * row_bytes;
                for plane_buf in [r_plane, g_plane, b_plane] {
                    let (head, tail) = plane_buf.split_at_mut(h * row_bytes);
                    let last_row = &head[last_off..last_off + row_bytes];
                    for dst_row in tail.chunks_exact_mut(row_bytes) {
                        dst_row.copy_from_slice(last_row);
                    }
                }
            }
            Ok(ctx
                .from_host_bf16(&bytes, [1, 3, out_h, out_w])?
                .with_layout(Layout::Nchw))
        }
        DType::F32 => {
            let lut = rgb8_to_f32_lut();
            let mut data = vec![0.0f32; total];
            let (r_plane, gb_planes) = data.split_at_mut(plane);
            let (g_plane, b_plane) = gb_planes.split_at_mut(plane);

            let src_row_bytes = w * 3;
            for y in 0..h {
                let src_row = &frame.rgb[y * src_row_bytes..(y + 1) * src_row_bytes];
                let dst_off = y * out_w;
                let r_row = &mut r_plane[dst_off..dst_off + out_w];
                let g_row = &mut g_plane[dst_off..dst_off + out_w];
                let b_row = &mut b_plane[dst_off..dst_off + out_w];

                for (x, px) in src_row.as_chunks::<3>().0.iter().enumerate() {
                    r_row[x] = lut[px[0] as usize];
                    g_row[x] = lut[px[1] as usize];
                    b_row[x] = lut[px[2] as usize];
                }
                if pad_w > 0 {
                    let (rl, gl, bl) = (r_row[w - 1], g_row[w - 1], b_row[w - 1]);
                    r_row[w..out_w].fill(rl);
                    g_row[w..out_w].fill(gl);
                    b_row[w..out_w].fill(bl);
                }
            }
            if pad_h > 0 {
                let last_off = (h - 1) * out_w;
                for plane_buf in [r_plane, g_plane, b_plane] {
                    let (head, tail) = plane_buf.split_at_mut(h * out_w);
                    let last_row = &head[last_off..last_off + out_w];
                    for dst_row in tail.chunks_exact_mut(out_w) {
                        dst_row.copy_from_slice(last_row);
                    }
                }
            }
            Ok(ctx
                .from_host_f32(&data, [1, 3, out_h, out_w])?
                .with_layout(Layout::Nchw))
        }
        dt => Err(Error::Unsupported(format!(
            "RelayVSR only supports F32 and BF16 activations, got {dt}"
        ))),
    }
}

/// 2D bilinear interpolation (`F.interpolate(..., mode="bilinear", align_corners=False)`)
/// over 4D NCHW `[B, C, H_in, W_in] -> [B, C, out_h, out_w]`.
///
/// Executes natively on GPU (`nn::interpolate_2d_bilinear`, zero D2H/H2D round-trip) and CPU.
pub fn bilinear_upsample_2d(
    ctx: &StepCtx,
    x: &Tensor,
    out_h: usize,
    out_w: usize,
) -> Result<Tensor> {
    nn::interpolate_2d_bilinear(ctx, x, out_h, out_w, false)
}

#[inline]
fn bicubic_keys_weight_f32(x: f32) -> f32 {
    let ax = x.abs();
    if ax <= 1.0 {
        ((1.25 * ax - 2.25) * ax) * ax + 1.0
    } else if ax < 2.0 {
        ((-0.75 * ax + 3.75) * ax - 6.0) * ax + 3.0
    } else {
        0.0
    }
}

/// Rayon-parallelized separable f32 bicubic resize (`align_corners = false`, Keys `a = -0.75`,
/// matching PyTorch `F.interpolate(..., mode="bicubic", align_corners=False)`).
fn resize_bicubic_chw_f32_par(
    src: &[f32],
    channels: usize,
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
) -> Vec<f32> {
    let build_taps = |in_len: usize, out_len: usize| -> Vec<([usize; 4], [f32; 4])> {
        let max_i = (in_len - 1) as isize;
        (0..out_len)
            .map(|o| {
                let s = ((o as f32) + 0.5) * (in_len as f32) / (out_len as f32) - 0.5;
                let base = s.floor() as isize;
                let t = s - (base as f32);
                let idx = [
                    (base - 1).clamp(0, max_i) as usize,
                    base.clamp(0, max_i) as usize,
                    (base + 1).clamp(0, max_i) as usize,
                    (base + 2).clamp(0, max_i) as usize,
                ];
                let w = [
                    bicubic_keys_weight_f32(t + 1.0),
                    bicubic_keys_weight_f32(t),
                    bicubic_keys_weight_f32(1.0 - t),
                    bicubic_keys_weight_f32(2.0 - t),
                ];
                (idx, w)
            })
            .collect()
    };
    let x_taps = build_taps(in_w, out_w);
    let y_taps = build_taps(in_h, out_h);

    let in_plane = in_h * in_w;
    let tmp_plane = in_h * out_w;
    let mut tmp = vec![0.0f32; channels * tmp_plane];
    tmp.par_chunks_mut(out_w)
        .enumerate()
        .for_each(|(global_row, dst_row)| {
            let c = global_row / in_h;
            let y = global_row % in_h;
            let src_row = &src[c * in_plane + y * in_w..c * in_plane + (y + 1) * in_w];
            for (ox, slot) in dst_row.iter_mut().enumerate() {
                let (ix, wx) = x_taps[ox];
                *slot = src_row[ix[0]] * wx[0]
                    + src_row[ix[1]] * wx[1]
                    + src_row[ix[2]] * wx[2]
                    + src_row[ix[3]] * wx[3];
            }
        });

    let out_plane = out_h * out_w;
    let mut out = vec![0.0f32; channels * out_plane];
    out.par_chunks_mut(out_w)
        .enumerate()
        .for_each(|(global_row, dst_row)| {
            let c = global_row / out_h;
            let oy = global_row % out_h;
            let (iy, wy) = y_taps[oy];
            let base = c * tmp_plane;
            let r0 = &tmp[base + iy[0] * out_w..base + (iy[0] + 1) * out_w];
            let r1 = &tmp[base + iy[1] * out_w..base + (iy[1] + 1) * out_w];
            let r2 = &tmp[base + iy[2] * out_w..base + (iy[2] + 1) * out_w];
            let r3 = &tmp[base + iy[3] * out_w..base + (iy[3] + 1) * out_w];
            for (ox, slot) in dst_row.iter_mut().enumerate() {
                *slot = r0[ox] * wy[0] + r1[ox] * wy[1] + r2[ox] * wy[2] + r3[ox] * wy[3];
            }
        });
    out
}

/// Download a contiguous NCHW `[1, 3, H, W]` tensor to host as compact `BF16` bytes in
/// interleaved `NHWC` `[1, H, W, 3]` layout using native GPU `to_dtype(Bf16)` +
/// `to_layout(Layout::Nhwc)` (`nchw_to_nhwc_bf16` kernel on CUDA), cutting PCIe D2H 2× vs FP32
/// and avoiding host-side planar gather & single-threaded `decode_bytes_to_f32`.
fn download_nchw_as_hwc_bf16_bytes(ctx: &StepCtx, nchw: &Tensor) -> Result<Vec<u8>> {
    let bf16 = nn::to_dtype(ctx, nchw, DType::Bf16)?.with_layout(Layout::Nchw);
    let hwc = nn::to_layout(ctx, &bf16, Layout::Nhwc)?;
    ctx.to_host_bytes(&hwc)
}

/// Download a contiguous tensor to `Vec<f32>` without single-threaded `decode_bytes_to_f32`
/// overhead on `BF16` (or CUDA `F32` -> compact `BF16` 2× smaller D2H + Rayon decode).
fn download_tensor_as_f32_par(ctx: &StepCtx, tensor: &Tensor) -> Result<Vec<f32>> {
    if tensor.dtype() == DType::Bf16 || ctx.engine().is_cuda() {
        let bf16 = nn::to_dtype(ctx, tensor, DType::Bf16)?;
        let raw = ctx.to_host_bytes(&bf16)?;
        let n = raw.len() / 2;
        let mut out = vec![0.0f32; n];
        out.par_chunks_mut(4096)
            .zip(raw.par_chunks_exact(4096 * 2))
            .for_each(|(dst, src)| {
                for (d, pair) in dst.iter_mut().zip(src.as_chunks::<2>().0) {
                    *d = bf16_bits_to_f32(u16::from_le_bytes(*pair));
                }
            });
        let rem_start = (n / 4096) * 4096;
        for (d, pair) in out[rem_start..]
            .iter_mut()
            .zip(raw[rem_start * 2..].as_chunks::<2>().0)
        {
            *d = bf16_bits_to_f32(u16::from_le_bytes(*pair));
        }
        Ok(out)
    } else {
        ctx.to_host_f32(tensor)
    }
}

/// Pack contiguous HWC `[fit_h, fit_w, 3]` BF16 bytes into a centered black RGB8 `canvas` via the
/// 64 KiB L1-hot [`bf16_to_rgb8_lut`] (zero FP arithmetic, zero `Vec<f32>`, Rayon-parallelized).
fn pack_hwc_bf16_to_rgb_canvas(
    hwc_bf16_bytes: &[u8],
    fit_w: usize,
    fit_h: usize,
    canvas: (usize, usize),
) -> Result<RgbFrame> {
    let expected = fit_h
        .checked_mul(fit_w)
        .and_then(|n| n.checked_mul(6))
        .ok_or_else(|| Error::Config("pack_hwc_bf16_to_rgb_canvas byte length overflow".into()))?;
    if hwc_bf16_bytes.len() != expected {
        return Err(Error::Config(format!(
            "pack_hwc_bf16_to_rgb_canvas got {} bytes != expected {expected} for {fit_w}x{fit_h}x3 bf16",
            hwc_bf16_bytes.len()
        )));
    }
    let lut = bf16_to_rgb8_lut();
    let mut rgb = vec![0u8; canvas.0 * canvas.1 * 3];
    let left = (canvas.0 - fit_w) / 2;
    let top = (canvas.1 - fit_h) / 2;
    let dst_row_bytes = canvas.0 * 3;
    let src_row_bytes = fit_w * 3 * 2;
    rgb[top * dst_row_bytes..(top + fit_h) * dst_row_bytes]
        .par_chunks_mut(dst_row_bytes)
        .zip(hwc_bf16_bytes.par_chunks_exact(src_row_bytes))
        .for_each(|(dst_row, src_row)| {
            let dst_slice = &mut dst_row[left * 3..(left + fit_w) * 3];
            for (d, pair) in dst_slice.iter_mut().zip(src_row.as_chunks::<2>().0) {
                *d = lut[u16::from_le_bytes(*pair) as usize];
            }
        });
    RgbFrame::new(canvas.0, canvas.1, rgb)
}

/// Download a contiguous NCHW `[1, 3, H, W]` tensor directly as packed RGB8 `[H, W, 3]` bytes
/// on CUDA (halving PCIe D2H traffic vs BF16 with bit-exact `bf16_to_rgb8_lut` rounding), or
/// fall back to compact HWC BF16 D2H + Rayon 64 KiB LUT pack on CPU / older sidecars.
fn download_nchw_to_rgb_canvas(
    ctx: &StepCtx,
    nchw: &Tensor,
    fit_w: usize,
    fit_h: usize,
    canvas: (usize, usize),
) -> Result<RgbFrame> {
    let maybe_rgb8: Option<Vec<u8>> = ctx.scope(|s| {
        let bf16 = nn::to_dtype(s, nchw, DType::Bf16)?.with_layout(Layout::Nchw);
        match nn::nchw_to_rgb8_neg1_pos1_cuda_if_supported(s, &bf16)? {
            Some(rgb8) => Ok(Some(s.to_host_bytes(&rgb8)?)),
            None => Ok(None),
        }
    })?;
    if let Some(hwc_rgb8) = maybe_rgb8 {
        return pack_hwc_rgb8_to_rgb_canvas(hwc_rgb8, fit_w, fit_h, canvas);
    }
    let hwc_bf16 = ctx.scope(|s| download_nchw_as_hwc_bf16_bytes(s, nchw))?;
    pack_hwc_bf16_to_rgb_canvas(&hwc_bf16, fit_w, fit_h, canvas)
}

/// Pack contiguous HWC `[fit_h, fit_w, 3]` RGB8 bytes into a centered black RGB8 `canvas`
/// (zero-copy when `canvas == (fit_w, fit_h)`).
fn pack_hwc_rgb8_to_rgb_canvas(
    hwc_rgb8: Vec<u8>,
    fit_w: usize,
    fit_h: usize,
    canvas: (usize, usize),
) -> Result<RgbFrame> {
    let expected = fit_h
        .checked_mul(fit_w)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| Error::Config("pack_hwc_rgb8_to_rgb_canvas byte length overflow".into()))?;
    if hwc_rgb8.len() != expected {
        return Err(Error::Config(format!(
            "pack_hwc_rgb8_to_rgb_canvas got {} bytes != expected {expected} for {fit_w}x{fit_h}x3 rgb8",
            hwc_rgb8.len()
        )));
    }
    if canvas == (fit_w, fit_h) {
        return RgbFrame::new(fit_w, fit_h, hwc_rgb8);
    }
    let mut rgb = vec![0u8; canvas.0 * canvas.1 * 3];
    let left = (canvas.0 - fit_w) / 2;
    let top = (canvas.1 - fit_h) / 2;
    let dst_row_bytes = canvas.0 * 3;
    let src_row_bytes = fit_w * 3;
    rgb[top * dst_row_bytes..(top + fit_h) * dst_row_bytes]
        .par_chunks_mut(dst_row_bytes)
        .zip(hwc_rgb8.par_chunks_exact(src_row_bytes))
        .for_each(|(dst_row, src_row)| {
            dst_row[left * 3..(left + fit_w) * 3].copy_from_slice(src_row);
        });
    RgbFrame::new(canvas.0, canvas.1, rgb)
}

/// Crop a padded 4× frame `[1, 3, H_4x_pad, W_4x_pad]` in `[-1, 1]` to `4 × (src_height, src_width)`,
/// scale to `fitted` (`area` if downscaling, `bicubic` if upscaling), quantize to RGB8, and center
/// on a black `canvas` (matching `relayvsr::__init__::finish`).
pub fn finish_frame_to_rgb8(
    ctx: &StepCtx,
    upscaled_4x: &Tensor,
    src_width: usize,
    src_height: usize,
    fitted: (usize, usize),
    canvas: (usize, usize),
) -> Result<RgbFrame> {
    upscaled_4x.validate_live()?;
    if upscaled_4x.ndim() != 4 || upscaled_4x.dim(0)? != 1 || upscaled_4x.dim(1)? != 3 {
        return Err(Error::Config(format!(
            "finish_frame_to_rgb8 expects [1, 3, H, W], got {:?}",
            upscaled_4x.shape()
        )));
    }
    let crop_h = src_height
        .checked_mul(4)
        .ok_or_else(|| Error::Config("finish_frame_to_rgb8 crop_h overflow".into()))?;
    let crop_w = src_width
        .checked_mul(4)
        .ok_or_else(|| Error::Config("finish_frame_to_rgb8 crop_w overflow".into()))?;
    if crop_h == 0 || crop_w == 0 {
        return Err(Error::Config(format!(
            "finish_frame_to_rgb8 requires non-zero source dimensions, got ({src_height}, {src_width})"
        )));
    }
    if upscaled_4x.dim(2)? < crop_h || upscaled_4x.dim(3)? < crop_w {
        return Err(Error::Config(format!(
            "finish_frame_to_rgb8 tensor {:?} smaller than 4x source ({crop_h}, {crop_w})",
            upscaled_4x.shape()
        )));
    }
    if fitted.0 == 0 || fitted.1 == 0 || canvas.0 < fitted.0 || canvas.1 < fitted.1 {
        return Err(Error::Config(format!(
            "finish_frame_to_rgb8 invalid fitted={fitted:?} / canvas={canvas:?}"
        )));
    }

    let (fit_w, fit_h) = fitted;
    if (crop_w, crop_h) == fitted {
        // Fast path: crop -> GPU packed RGB8 (`nchw_to_rgb8`, 1B/elem D2H, zero CPU LUT) when
        // available on CUDA, falling back to compact BF16 NHWC D2H + Rayon 64 KiB LUT pack.
        return ctx.scope(|s| {
            let cropped = nn::contiguous(
                s,
                &upscaled_4x.narrow(2, 0, crop_h)?.narrow(3, 0, crop_w)?,
            )?;
            download_nchw_to_rgb_canvas(s, &cropped, fit_w, fit_h, canvas)
        });
    }

    let gpu_bicubic_ok = ctx.engine().is_cuda()
        && (nn::has_cuda_compact_bicubic(ctx, upscaled_4x.dtype())
            || (crop_w.saturating_mul(fit_w) <= 16_000_000
                && crop_h.saturating_mul(fit_h) <= 16_000_000));
    if fit_w >= crop_w && gpu_bicubic_ok {
        // Fast GPU compact 4-tap Keys bicubic (or dense cuBLASLt fallback) followed by GPU
        // packed RGB8 conversion + 1B/elem D2H (halving PCIe readback vs BF16).
        return ctx.scope(|s| {
            let cropped = nn::contiguous(
                s,
                &upscaled_4x.narrow(2, 0, crop_h)?.narrow(3, 0, crop_w)?,
            )?;
            let resized = nn::interpolate_2d_bicubic(s, &cropped, fit_h, fit_w, false)?;
            download_nchw_to_rgb_canvas(s, &resized, fit_w, fit_h, canvas)
        });
    }

    let crop_f32 = ctx.scope(|s| {
        let cropped = nn::contiguous(
            s,
            &upscaled_4x.narrow(2, 0, crop_h)?.narrow(3, 0, crop_w)?,
        )?;
        download_tensor_as_f32_par(s, &cropped)
    })?;
    let fitted_f32 = if fit_w < crop_w {
        strassen_media::resize::resize_area_chw_f32(&crop_f32, 3, crop_h, crop_w, fit_h, fit_w)
            .map_err(|e| Error::Config(e.to_string()))?
    } else {
        // Host Rayon-parallelized separable f32 bicubic fallback (CPU or >16M weight matrix).
        resize_bicubic_chw_f32_par(&crop_f32, 3, crop_h, crop_w, fit_h, fit_w)
    };

    let mut rgb = vec![0u8; canvas.0 * canvas.1 * 3];
    let left = (canvas.0 - fit_w) / 2;
    let top = (canvas.1 - fit_h) / 2;
    let plane = fit_h * fit_w;
    let canvas_w = canvas.0;
    let row_bytes = canvas_w * 3;
    let r_plane = &fitted_f32[0..plane];
    let g_plane = &fitted_f32[plane..2 * plane];
    let b_plane = &fitted_f32[2 * plane..3 * plane];
    rgb[top * row_bytes..(top + fit_h) * row_bytes]
        .par_chunks_mut(row_bytes)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let src_row = y * fit_w;
            let dst_slice = &mut dst_row[left * 3..(left + fit_w) * 3];
            for x in 0..fit_w {
                let s = src_row + x;
                let d = x * 3;
                dst_slice[d] = ((r_plane[s] + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8;
                dst_slice[d + 1] = ((g_plane[s] + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8;
                dst_slice[d + 2] = ((b_plane[s] + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8;
            }
        });
    RgbFrame::new(canvas.0, canvas.1, rgb)
}

/// Deterministic zero-dependency Gaussian PRNG (`SplitMix64` + Box-Muller) for keyframe noise.
pub use strassen_components::fixture::DeterministicNormalRng as DeterministicNoiseRng;

/// End-to-end streaming RelayVSR video super-resolution pipeline (`WanVSR` -> `FlashVSR`).
///
/// Retains reusable fixed-VA persistent caches (`FlashDecodeCache`, `FlashConditionCache`,
/// `WanKeyframeCache`) across warm invokes so CUDA graphs, static prompt KVs, and staging
/// buffers survive across requests and release cleanly via [`Self::clear_ephemera`].
///
/// Field declaration order is safety-critical: cached `StepGraph` owners drop BEFORE `wan`/`flash`
/// weights and any owning `Engine`.
#[derive(Debug)]
pub struct RelayVsrPipeline {
    decode_cache: Option<FlashDecodeCache>,
    condition_cache: Option<FlashConditionCache>,
    wan_cache: Option<WanKeyframeCache>,
    pub wan: WanVsr,
    pub flash: FlashVsr,
    pub dtype: DType,
}

fn validate_pipeline_dtype(dtype: DType) -> Result<()> {
    if !matches!(dtype, DType::F32 | DType::Bf16) {
        return Err(Error::Config(format!(
            "RelayVsrPipeline only supports DType::F32 or DType::Bf16, got {dtype}"
        )));
    }
    Ok(())
}

impl RelayVsrPipeline {
    /// Load both `WanVSR` (834 tensors) and `FlashVSR` (200 tensors) through `WeightLoader`s.
    pub fn load(
        wan_loader: &WeightLoader,
        flash_loader: &WeightLoader,
        config: &RelayVsrConfig,
        dtype: DType,
    ) -> Result<Self> {
        validate_pipeline_dtype(dtype)?;
        config.validate()?;
        let wan = WanVsr::load(wan_loader, &config.wan)?;
        let flash = FlashVsr::load(flash_loader, &config.flash)?;
        Ok(Self {
            decode_cache: None,
            condition_cache: None,
            wan_cache: None,
            wan,
            flash,
            dtype,
        })
    }

    /// Release all cached persistent GPU staging buffers and captured `StepGraph`s
    /// (`FlashDecodeCache`, `FlashConditionCache`, `WanKeyframeCache`) cleanly on VRAM pressure
    /// or warm-runner eviction.
    pub fn clear_ephemera(&mut self) {
        if let Some(ref mut c) = self.decode_cache {
            c.clear();
        }
        self.decode_cache = None;
        if let Some(ref mut c) = self.condition_cache {
            c.clear();
        }
        self.condition_cache = None;
        if let Some(ref mut c) = self.wan_cache {
            c.clear();
        }
        self.wan_cache = None;
    }

    /// True when any persistent warm streaming cache (`decode` / `condition` / `wan`) is populated.
    #[inline]
    pub fn has_warm_caches(&self) -> bool {
        self.decode_cache.as_ref().is_some_and(|c| !c.is_empty())
            || self.condition_cache.as_ref().is_some_and(|c| !c.is_empty())
            || self.wan_cache.as_ref().is_some_and(|c| !c.is_empty())
    }

    /// Generate and prime one keyframe condition from a padded LR frame `[1, 3, h_pad, w_pad]`:
    /// `bilinear_4x` -> `WanVSR::keyframe` (updating `ring`) -> `FlashVSR::condition`.
    pub fn make_keyframe_condition(
        &mut self,
        ctx: &mut StepCtx,
        padded_frame: &Tensor,
        ring: &mut KvRingCache,
        rng: &mut DeterministicNoiseRng,
    ) -> Result<FlashCondition> {
        padded_frame.validate_live()?;
        let (b, _, h, w) = (
            padded_frame.dim(0)?,
            padded_frame.dim(1)?,
            padded_frame.dim(2)?,
            padded_frame.dim(3)?,
        );
        let h4 = h
            .checked_mul(4)
            .ok_or_else(|| Error::Config("RelayVsrPipeline 4x height overflow".into()))?;
        let w4 = w
            .checked_mul(4)
            .ok_or_else(|| Error::Config("RelayVsrPipeline 4x width overflow".into()))?;
        let lh = h4 / 16;
        let lw = w4 / 16;
        let noise_numel = b
            .checked_mul(self.wan.config.in_channels)
            .and_then(|v| v.checked_mul(lh))
            .and_then(|v| v.checked_mul(lw))
            .ok_or_else(|| Error::Config("RelayVsrPipeline noise numel overflow".into()))?;
        let noise_vals = rng.next_gaussian_vec(noise_numel);

        let latent = ctx.scope_mut(|s| {
            let frame_cast = nn::to_dtype(s, padded_frame, self.dtype)?;
            let upsampled_4x = bilinear_upsample_2d(s, &frame_cast, h4, w4)?;
            let noise = upload_f32_in_dtype(
                s,
                &noise_vals,
                &[b, self.wan.config.in_channels, lh, lw],
                self.dtype,
            )?;
            let key_latent = self.wan.keyframe(s, &upsampled_4x, &noise, ring)?;
            persist_tensor(s, &key_latent)
        })?;
        self.flash.condition(ctx, &latent)
    }

    /// Cached streaming variant of [`Self::make_keyframe_condition`] using persistent
    /// [`WanKeyframeCache`] (auto-switching between GPU-resident and host-streamed KV ring) and
    /// optional [`FlashConditionCache`] (`StepGraph` capture/replay when VRAM budget permits).
    fn make_keyframe_condition_cached(
        &mut self,
        ctx: &mut StepCtx,
        padded_frame: &Tensor,
        rng: &mut DeterministicNoiseRng,
        wan_cache: &mut WanKeyframeCache,
        condition_cache: Option<&mut FlashConditionCache>,
    ) -> Result<FlashCondition> {
        padded_frame.validate_live()?;
        let (b, _, h, w) = (
            padded_frame.dim(0)?,
            padded_frame.dim(1)?,
            padded_frame.dim(2)?,
            padded_frame.dim(3)?,
        );
        let h4 = h
            .checked_mul(4)
            .ok_or_else(|| Error::Config("RelayVsrPipeline 4x height overflow".into()))?;
        let w4 = w
            .checked_mul(4)
            .ok_or_else(|| Error::Config("RelayVsrPipeline 4x width overflow".into()))?;
        let lh = h4 / 16;
        let lw = w4 / 16;
        let noise_numel = b
            .checked_mul(self.wan.config.in_channels)
            .and_then(|v| v.checked_mul(lh))
            .and_then(|v| v.checked_mul(lw))
            .ok_or_else(|| Error::Config("RelayVsrPipeline noise numel overflow".into()))?;
        let noise_vals = rng.next_gaussian_vec(noise_numel);

        let latent = ctx.scope_mut(|s| {
            let frame_cast = nn::to_dtype(s, padded_frame, self.dtype)?;
            let upsampled_4x = bilinear_upsample_2d(s, &frame_cast, h4, w4)?;
            let noise = upload_f32_in_dtype(
                s,
                &noise_vals,
                &[b, self.wan.config.in_channels, lh, lw],
                self.dtype,
            )?;
            let key_latent = self.wan.keyframe_cached(s, &upsampled_4x, &noise, wan_cache)?;
            persist_tensor(s, &key_latent)
        })?;
        match condition_cache {
            Some(cc) => self.flash.condition_cached(ctx, &latent, cc),
            None => self.flash.condition(ctx, &latent),
        }
    }

    /// Shared streaming window state machine: uploads strictly `O(1)` padded LR frame tensors at a
    /// time (holding only frame indices in `pending_indices` instead of `window_size` live GPU
    /// tensors), generates one `WanVSR` keyframe every `window_size - 1` frames, bounds
    /// `FlashDecodeCache` / `FlashConditionCache` against `engine.vram_budget_bytes()`, and
    /// invokes `emit` inline on each decoded 4× frame inside a bounded scratch scope.
    fn stream_windows<LoadFn, EmitFn>(
        &mut self,
        ctx: &mut StepCtx,
        frame_count: usize,
        options: &UpscaleOptions,
        mut load_padded: LoadFn,
        mut emit: EmitFn,
    ) -> Result<usize>
    where
        LoadFn: FnMut(&StepCtx, usize) -> Result<Tensor>,
        EmitFn: FnMut(&StepCtx, &Tensor) -> Result<()>,
    {
        if frame_count == 0 {
            return Ok(0);
        }

        ctx.check_cancelled()?;
        let frame0 = ctx.scope(|s| load_padded(s, 0))?;
        let (pad_b, pad_h, pad_w) = (frame0.dim(0)?, frame0.dim(2)?, frame0.dim(3)?);
        let use_flash_caches = should_use_flash_caches(
            &self.flash.config,
            pad_b,
            pad_h / FLASH_ENCODER_SCALE,
            pad_w / FLASH_ENCODER_SCALE,
            self.dtype,
            ctx.engine().vram_budget_bytes(),
        );

        let mut rng = DeterministicNoiseRng::new(options.seed);
        let use_graphs = ctx.engine().is_cuda();
        let mut wan_cache = match self.wan_cache.take() {
            Some(mut c) => {
                c.reset_stream();
                c
            }
            None => WanKeyframeCache::new(self.wan.config.ring_keyframes, use_graphs)?,
        };
        let mut decode_cache = if use_flash_caches {
            Some(
                self.decode_cache
                    .take()
                    .unwrap_or_else(|| FlashDecodeCache::new(use_graphs)),
            )
        } else {
            if let Some(mut stale) = self.decode_cache.take() {
                if ctx.engine().is_cuda() {
                    let _ = ctx.engine().sync_compute();
                }
                stale.clear();
            }
            None
        };
        let mut condition_cache = if use_flash_caches {
            Some(
                self.condition_cache
                    .take()
                    .unwrap_or_else(|| FlashConditionCache::new(use_graphs)),
            )
        } else {
            if let Some(mut stale) = self.condition_cache.take() {
                if ctx.engine().is_cuda() {
                    let _ = ctx.engine().sync_compute();
                }
                stale.clear();
            }
            None
        };

        let _plan_guard = ctx.engine().denoise_plan_guard();
        let result = (|| -> Result<usize> {
            let mut keyframes_generated = 0usize;

            let mut start_idx = 0usize;
            let mut start_cond = self.make_keyframe_condition_cached(
                ctx,
                &frame0,
                &mut rng,
                &mut wan_cache,
                condition_cache.as_mut(),
            )?;
            drop(frame0);
            keyframes_generated += 1;

            let stride = options.window_size - 1;
            let mut pending_indices: Vec<usize> = Vec::with_capacity(stride);
            let mut is_first_window = true;

            for idx in 1..frame_count {
                ctx.check_cancelled()?;
                pending_indices.push(idx);
                if pending_indices.len() == stride {
                    let end_idx = *pending_indices.last().expect("non-empty pending_indices");
                    let end_cond = {
                        let end_frame = ctx.scope(|s| load_padded(s, end_idx))?;
                        self.make_keyframe_condition_cached(
                            ctx,
                            &end_frame,
                            &mut rng,
                            &mut wan_cache,
                            condition_cache.as_mut(),
                        )?
                    };
                    keyframes_generated += 1;
                    self.decode_window_inline(
                        ctx,
                        start_idx,
                        &pending_indices,
                        &start_cond,
                        &end_cond,
                        is_first_window,
                        decode_cache.as_mut(),
                        &mut load_padded,
                        &mut emit,
                    )?;
                    is_first_window = false;
                    start_idx = end_idx;
                    start_cond = end_cond;
                    pending_indices.clear();
                }
            }

            if !pending_indices.is_empty() || is_first_window {
                let end_cond = if let Some(&end_idx) = pending_indices.last() {
                    keyframes_generated += 1;
                    let end_frame = ctx.scope(|s| load_padded(s, end_idx))?;
                    self.make_keyframe_condition_cached(
                        ctx,
                        &end_frame,
                        &mut rng,
                        &mut wan_cache,
                        condition_cache.as_mut(),
                    )?
                } else {
                    start_cond.clone()
                };
                self.decode_window_inline(
                    ctx,
                    start_idx,
                    &pending_indices,
                    &start_cond,
                    &end_cond,
                    is_first_window,
                    decode_cache.as_mut(),
                    &mut load_padded,
                    &mut emit,
                )?;
            }

            Ok(keyframes_generated)
        })();

        // Persist warm caches back onto `self` on success (releasing any host-streamed KV ring
        // buffers so idle host RAM is not pinned between warm invokes), or drop cleanly on error.
        if result.is_ok() {
            wan_cache.release_host_ring();
            self.decode_cache = decode_cache;
            self.condition_cache = condition_cache;
            self.wan_cache = Some(wan_cache);
        } else {
            if ctx.engine().is_cuda() {
                let _ = ctx.engine().sync_compute();
            }
            if let Some(ref mut dc) = decode_cache {
                dc.clear();
            }
            if let Some(ref mut cc) = condition_cache {
                cc.clear();
            }
            wan_cache.clear();
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_window_inline<LoadFn, EmitFn>(
        &mut self,
        ctx: &mut StepCtx,
        start_idx: usize,
        pending_indices: &[usize],
        start_cond: &FlashCondition,
        end_cond: &FlashCondition,
        is_first_window: bool,
        decode_cache: Option<&mut FlashDecodeCache>,
        load_padded: &mut LoadFn,
        emit: &mut EmitFn,
    ) -> Result<()>
    where
        LoadFn: FnMut(&StepCtx, usize) -> Result<Tensor>,
        EmitFn: FnMut(&StepCtx, &Tensor) -> Result<()>,
    {
        let total_in_window = 1 + pending_indices.len();
        if let Some(cache) = decode_cache {
            let mut hist_frames = 0usize;
            let mut prev_key = None;
            for offset in 0..total_in_window {
                ctx.check_cancelled()?;
                let frame_idx = if offset == 0 {
                    start_idx
                } else {
                    pending_indices[offset - 1]
                };
                let (next_hist, next_key) = ctx.scope_mut(|s| {
                    let frame = s.scope(|ls| load_padded(ls, frame_idx))?;
                    let (up, nh, key) = self.flash.decode_cached(
                        s,
                        &frame,
                        start_cond,
                        end_cond,
                        hist_frames,
                        prev_key,
                        cache,
                    )?;
                    if !(offset == 0 && !is_first_window) {
                        emit(s, &up)?;
                    }
                    Ok((nh, key))
                })?;
                hist_frames = next_hist;
                prev_key = Some(next_key);
            }
        } else {
            let mut history = FlashHistory::empty();
            for offset in 0..total_in_window {
                ctx.check_cancelled()?;
                let frame_idx = if offset == 0 {
                    start_idx
                } else {
                    pending_indices[offset - 1]
                };
                history = ctx.scope_mut(|s| {
                    let frame = s.scope(|ls| load_padded(ls, frame_idx))?;
                    let (up, next_hist) =
                        self.flash.decode(s, &frame, start_cond, end_cond, &history)?;
                    if !(offset == 0 && !is_first_window) {
                        emit(s, &up)?;
                    }
                    Ok(next_hist)
                })?;
            }
        }
        Ok(())
    }

    /// Streaming variant of [`Self::upscale_rgb_frames`]: invokes `on_frame` inline for each
    /// finished `canvas`-sized [`RgbFrame`] as soon as it is decoded so callers can overlap
    /// H.264/MP4 encoding on CPU with GPU `FlashVSR` decoding of subsequent frames.
    ///
    /// Returns `(keyframes_generated, warnings)`.
    pub fn upscale_rgb_frames_streaming<F>(
        &mut self,
        ctx: &mut StepCtx,
        frames: &[RgbFrame],
        options: &UpscaleOptions,
        mut on_frame: F,
    ) -> Result<(usize, Vec<String>)>
    where
        F: FnMut(RgbFrame) -> Result<()>,
    {
        options.validate()?;
        if frames.is_empty() {
            return Ok((0, Vec::new()));
        }
        let src_w = frames[0].width;
        let src_h = frames[0].height;
        if src_w == 0 || src_h == 0 {
            return Err(Error::Config(format!(
                "upscale_rgb_frames requires positive frame dimensions, got ({src_w}, {src_h})"
            )));
        }
        let expected_rgb = src_w
            .checked_mul(src_h)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| Error::Config("upscale_rgb_frames rgb byte length overflow".into()))?;
        for (idx, f) in frames.iter().enumerate() {
            if f.width != src_w || f.height != src_h {
                return Err(Error::Config(format!(
                    "upscale_rgb_frames frame {idx} size ({}, {}) != first frame ({src_w}, {src_h})",
                    f.width, f.height
                )));
            }
            if f.rgb.len() != expected_rgb {
                return Err(Error::Config(format!(
                    "upscale_rgb_frames frame {idx} rgb length {} != expected {expected_rgb}",
                    f.rgb.len()
                )));
            }
        }

        let (fitted, canvas) = output_sizes(src_w, src_h, options.resolution, options.aspect_ratio)?;
        if fitted.0 <= src_w && fitted.1 <= src_h && canvas == fitted {
            for f in frames {
                on_frame(f.clone())?;
            }
            return Ok((
                0,
                vec![format!(
                    "this video is {src_w}x{src_h}, already {}: it comes back as it is",
                    options.resolution.as_str()
                )],
            ));
        }

        let target_dtype = self.dtype;
        let keyframes_generated = self.stream_windows(
            ctx,
            frames.len(),
            options,
            |s, idx| frame_rgb8_to_padded_tensor(s, &frames[idx], target_dtype),
            |s, upscaled_4x| {
                let rgb = finish_frame_to_rgb8(s, upscaled_4x, src_w, src_h, fitted, canvas)?;
                on_frame(rgb)
            },
        )?;

        Ok((keyframes_generated, Vec::new()))
    }

    /// End-to-end RGB8 streaming video super-resolution (`1080p` / `1440p` / `2160p`), matching
    /// `relayvsr::__init__::upscale` (including resolution bypass warning when already large enough)
    /// while finishing each frame inline per window so persistent device memory stays `O(window_size)`.
    pub fn upscale_rgb_frames(
        &mut self,
        ctx: &mut StepCtx,
        frames: &[RgbFrame],
        options: &UpscaleOptions,
    ) -> Result<UpscaleResult> {
        let mut finished: Vec<RgbFrame> = Vec::with_capacity(frames.len());
        let (keyframes_generated, warnings) =
            self.upscale_rgb_frames_streaming(ctx, frames, options, |rgb| {
                finished.push(rgb);
                Ok(())
            })?;
        Ok(UpscaleResult {
            frames: finished,
            warnings,
            keyframes_generated,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use strassen::engine::Engine;
    use strassen::{QuantLane, SmArch};

    use super::*;
    use crate::wan_vsr::WanKvRingStorageMode;

    #[test]
    fn relayvsr_flash_cache_policy_bounds_persistent_memory_for_1344x768_under_32gib_and_6gib() {
        let (gib, mib) = (1u64 << 30, 1u64 << 20);
        let flash_cfg = FlashVsrConfig::canonical();
        // 1344x768 -> th=192, tw=336: x=64 MiB, kv_set=320 MiB -> 384 + 1024 + 1344 = 2752 MiB.
        assert_eq!(flash_caches_persistent_bytes(&flash_cfg, 1, 192, 336, DType::Bf16), 2752 * mib);
        assert!(should_use_flash_caches(&flash_cfg, 1, 192, 336, DType::Bf16, 32 * gib));
        assert!(should_use_flash_caches(&flash_cfg, 1, 192, 336, DType::Bf16, 24 * gib));
        assert!(!should_use_flash_caches(&flash_cfg, 1, 192, 336, DType::Bf16, 6 * gib));
        assert!(should_use_flash_caches(&flash_cfg, 1, 68, 120, DType::Bf16, 6 * gib));
    }

    #[test]
    fn relayvsr_pipeline_tight_vram_streaming_matches_cached_and_releases_host_ring() {
        let cfg = RelayVsrConfig::tiny_test();
        let (w, h) = (16, 16);
        let frames: Vec<RgbFrame> = (0..10usize)
            .map(|f| {
                RgbFrame::new(w, h, (0..(w * h * 3)).map(|i| ((i * 19 + f * 41) % 256) as u8).collect())
                    .unwrap()
            })
            .collect();
        let opts = UpscaleOptions {
            resolution: Resolution::Hd1080p,
            aspect_ratio: None,
            window_size: 3, // 6 keyframes across 10 frames -> wraps 4-slot KV ring
            seed: 42,
        };
        // Load synthetic CPU weights without coupling the loader's 512 MiB default activation
        // reserve to `tight_eng`'s 256 B cache-policy trigger budget; `ctx_tight` still executes
        // against `tight_eng` (`256 B`) to exercise tight-VRAM streaming and Flash cache disable.
        let load = || {
            RelayVsrPipeline::load(
                &WeightLoader::synthetic(QuantLane::Bf16, 101),
                &WeightLoader::synthetic(QuantLane::Bf16, 202),
                &cfg,
                DType::Bf16,
            )
            .unwrap()
        };
        let cached_eng = Engine::cpu_with_vram_budget(SmArch::Sm89, 24 * (1u64 << 30));
        let tight_eng = Engine::cpu_with_vram_budget(SmArch::Sm89, 256);
        let (mut pipe_cached, mut pipe_tight) = (load(), load());
        let mut ctx_cached =
            StepCtx::with_engine(Arc::clone(&cached_eng), 16 * 1024 * 1024).unwrap();
        let mut ctx_tight =
            StepCtx::with_engine(Arc::clone(&tight_eng), 16 * 1024 * 1024).unwrap();

        let run = |pipe: &mut RelayVsrPipeline, ctx: &mut StepCtx| -> (usize, Vec<Vec<u8>>) {
            let mut out = Vec::new();
            let kf = pipe
                .stream_windows(
                    ctx,
                    frames.len(),
                    &opts,
                    |s, idx| frame_rgb8_to_padded_tensor(s, &frames[idx], DType::Bf16),
                    |s, up| {
                        out.push(s.to_host_bytes(up)?);
                        Ok(())
                    },
                )
                .unwrap();
            (kf, out)
        };
        let (kf_cached, out_cached) = run(&mut pipe_cached, &mut ctx_cached);
        let (kf_tight, out_tight) = run(&mut pipe_tight, &mut ctx_tight);

        assert_eq!(kf_tight, kf_cached);
        assert!(kf_tight >= 5);
        assert_eq!(out_tight, out_cached);
        assert_eq!(ctx_tight.scratch().cursor(), 0);
        assert!(pipe_tight.decode_cache.is_none() && pipe_tight.condition_cache.is_none());
        let wan_cache = pipe_tight.wan_cache.as_ref().expect("wan_cache retained");
        assert_eq!(wan_cache.storage_mode(), Some(WanKvRingStorageMode::HostStreamed));
        assert_eq!(wan_cache.persistent_gpu_kv_bytes(), 0);
        assert_eq!(wan_cache.host_ring_bytes(), 0);
    }
}
