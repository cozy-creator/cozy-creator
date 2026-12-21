//! End-to-end streaming RelayVSR video super-resolution pipeline (`1080p` / `1440p` / `2160p`)
//! authored cleanly on `strassen::author` + `strassen::exec::CudaExecBackend`.
//!
//! Mirrors `packages/relayvsr/relayvsr/{__init__,model}.py`:
//! - Edge-replicate pads each low-resolution RGB8 frame to a multiple of [`FRAME_STRIDE`] (`8`),
//! - Generates one `WanVSR` keyframe latent every `window_size - 1` frames (`window_size = 16`
//!   default) while updating the 4-keyframe host-RAM unrotated [`KvRingCache`],
//! - Primes each endpoint keyframe latent through [`FlashVsr::condition`],
//! - Streams every frame in the window through [`FlashVsr::decode`] with 1-frame [`FlashHistory`]
//!   (re-decoding each subsequent window's start frame solely to seed `FlashHistory` without
//!   duplicating it in the output stream),
//! - Crops 4× output back to source extent, scales (`area` downscale or `bicubic` upscale) to
//!   `fitted`, and centers onto the target `canvas` (`1080p` / `1440p` / `2160p`).

#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use strassen::diffusion::{bf16_bits_to_f32, f32_to_bf16_bits};
use strassen::engine::Engine;
use strassen::tensor::DType;
use strassen::weights::WeightLoader;
use strassen::{Error, Result, SmArch};
use tensorfs::store::Checkpoint;

use crate::config::{FRAME_STRIDE, RelayVsrConfig};
use crate::flash_vsr::{FlashCondition, FlashHistory, FlashVsr, resize_bicubic_chw_f32_par};
use crate::wan_vsr::{KvRingCache, WanVsr};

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
    /// Optional 16:9 / custom letterbox canvas; `None` preserves source aspect ratio.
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
pub fn bf16_to_rgb8_lut() -> &'static [u8; 65536] {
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

fn validate_and_pad_dims(frame: &RgbFrame) -> Result<(usize, usize, usize, usize)> {
    let w = frame.width;
    let h = frame.height;
    if w == 0 || h == 0 {
        return Err(Error::Config(format!(
            "frame_rgb8_to_padded requires positive dimensions, got ({w}, {h})"
        )));
    }
    let expected_rgb = w
        .checked_mul(h)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| Error::Config("frame_rgb8_to_padded rgb byte length overflow".into()))?;
    if frame.rgb.len() != expected_rgb {
        return Err(Error::Config(format!(
            "frame_rgb8_to_padded rgb length {} != expected {expected_rgb} for {w}x{h}x3",
            frame.rgb.len()
        )));
    }
    let pad_w = (FRAME_STRIDE - (w % FRAME_STRIDE)) % FRAME_STRIDE;
    let pad_h = (FRAME_STRIDE - (h % FRAME_STRIDE)) % FRAME_STRIDE;
    let out_w = w
        .checked_add(pad_w)
        .ok_or_else(|| Error::Config("frame_rgb8_to_padded width overflow".into()))?;
    let out_h = h
        .checked_add(pad_h)
        .ok_or_else(|| Error::Config("frame_rgb8_to_padded height overflow".into()))?;
    Ok((out_h, out_w, pad_h, pad_w))
}

/// Edge-replicate pad an [`RgbFrame`] to multiples of [`FRAME_STRIDE`] (`8`) and normalize into
/// NCHW `[1, 3, h_pad, w_pad]` FP32 in `[-1.0, 1.0]` (`x / 127.5 - 1.0`).
pub fn frame_rgb8_to_padded_f32(frame: &RgbFrame) -> Result<(Vec<f32>, usize, usize)> {
    let (out_h, out_w, pad_h, pad_w) = validate_and_pad_dims(frame)?;
    let (w, h) = (frame.width, frame.height);
    let plane = out_h * out_w;
    let lut = rgb8_to_f32_lut();
    let mut data = vec![0.0_f32; 3 * plane];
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
    Ok((data, out_h, out_w))
}

/// Edge-replicate pad an [`RgbFrame`] directly into little-endian BF16 NCHW `[1, 3, h_pad, w_pad]`
/// bytes using the 256-entry LUT (zero intermediate `Vec<f32>`).
pub fn frame_rgb8_to_padded_bf16_bytes(frame: &RgbFrame) -> Result<(Vec<u8>, usize, usize)> {
    let (out_h, out_w, pad_h, pad_w) = validate_and_pad_dims(frame)?;
    let (w, h) = (frame.width, frame.height);
    let plane_bytes = out_h * out_w * 2;
    let row_bytes = out_w * 2;
    let lut = rgb8_to_bf16_lut();
    let mut bytes = vec![0u8; 3 * plane_bytes];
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
    Ok((bytes, out_h, out_w))
}

/// PyTorch-exact 2D bilinear interpolation (`align_corners = false`) over 4D NCHW
/// `[B, C, H_in, W_in] -> [B, C, out_h, out_w]` in FP32.
pub fn bilinear_upsample_2d_f32(
    src: &[f32],
    shape: [usize; 4],
    out_h: usize,
    out_w: usize,
) -> Result<Vec<f32>> {
    let [b, c, h_in, w_in] = shape;
    if b == 0 || c == 0 || h_in == 0 || w_in == 0 || out_h == 0 || out_w == 0 {
        return Err(Error::Config(format!(
            "bilinear_upsample_2d_f32 requires positive dims, got {shape:?} -> ({out_h}, {out_w})"
        )));
    }
    if src.len() != b * c * h_in * w_in {
        return Err(Error::Config(format!(
            "bilinear_upsample_2d_f32 len {} != shape {shape:?}",
            src.len()
        )));
    }
    if h_in == out_h && w_in == out_w {
        return Ok(src.to_vec());
    }

    let scale_y = (h_in as f32) / (out_h as f32);
    let scale_x = (w_in as f32) / (out_w as f32);
    let y_taps: Vec<(usize, usize, f32)> = (0..out_h)
        .map(|oy| {
            let sy = ((oy as f32) + 0.5) * scale_y - 0.5;
            let cl = sy.clamp(0.0, (h_in - 1) as f32);
            let y0 = cl.floor() as usize;
            let y1 = (y0 + 1).min(h_in - 1);
            (y0, y1, cl - (y0 as f32))
        })
        .collect();
    let x_taps: Vec<(usize, usize, f32)> = (0..out_w)
        .map(|ox| {
            let sx = ((ox as f32) + 0.5) * scale_x - 0.5;
            let cl = sx.clamp(0.0, (w_in - 1) as f32);
            let x0 = cl.floor() as usize;
            let x1 = (x0 + 1).min(w_in - 1);
            (x0, x1, cl - (x0 as f32))
        })
        .collect();

    let in_hw = h_in * w_in;
    let out_hw = out_h * out_w;
    let mut out = vec![0.0_f32; b * c * out_hw];
    out.par_chunks_mut(out_hw)
        .enumerate()
        .for_each(|(plane_idx, dst_plane)| {
            let src_plane = &src[plane_idx * in_hw..(plane_idx + 1) * in_hw];
            for (oy, &(y0, y1, wy)) in y_taps.iter().enumerate() {
                let r0 = &src_plane[y0 * w_in..(y0 + 1) * w_in];
                let r1 = &src_plane[y1 * w_in..(y1 + 1) * w_in];
                let wy0 = 1.0 - wy;
                let dst_row = &mut dst_plane[oy * out_w..(oy + 1) * out_w];
                for (ox, &(x0, x1, wx)) in x_taps.iter().enumerate() {
                    let wx0 = 1.0 - wx;
                    let top = r0[x0] * wx0 + r0[x1] * wx;
                    let bot = r1[x0] * wx0 + r1[x1] * wx;
                    dst_row[ox] = top * wy0 + bot * wy;
                }
            }
        });
    Ok(out)
}

/// Crop a padded 4× NCHW FP32 frame `[1, 3, pad_h, pad_w]` in `[-1, 1]` to `4 × (src_height, src_width)`,
/// scale to `fitted` (`area` if downscaling, `bicubic` if upscaling), quantize to RGB8, and center
/// on a black `canvas` (matching `relayvsr::__init__::finish`).
#[allow(clippy::too_many_arguments)]
pub fn finish_frame_to_rgb8(
    upscaled_4x_nchw: &[f32],
    pad_h: usize,
    pad_w: usize,
    src_width: usize,
    src_height: usize,
    fitted: (usize, usize),
    canvas: (usize, usize),
) -> Result<RgbFrame> {
    if upscaled_4x_nchw.len() != 3 * pad_h * pad_w {
        return Err(Error::Config(format!(
            "finish_frame_to_rgb8 len {} != 3 * {pad_h} * {pad_w}",
            upscaled_4x_nchw.len()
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
    if pad_h < crop_h || pad_w < crop_w {
        return Err(Error::Config(format!(
            "finish_frame_to_rgb8 padded ({pad_h}, {pad_w}) smaller than 4x source ({crop_h}, {crop_w})"
        )));
    }
    if fitted.0 == 0 || fitted.1 == 0 || canvas.0 < fitted.0 || canvas.1 < fitted.1 {
        return Err(Error::Config(format!(
            "finish_frame_to_rgb8 invalid fitted={fitted:?} / canvas={canvas:?}"
        )));
    }

    let (fit_w, fit_h) = fitted;
    let crop_plane = crop_h * crop_w;
    let pad_plane = pad_h * pad_w;
    let cropped = if pad_h == crop_h && pad_w == crop_w {
        upscaled_4x_nchw.to_vec()
    } else {
        let mut buf = vec![0.0_f32; 3 * crop_plane];
        for c in 0..3 {
            let s_base = c * pad_plane;
            let d_base = c * crop_plane;
            for y in 0..crop_h {
                buf[d_base + y * crop_w..d_base + (y + 1) * crop_w]
                    .copy_from_slice(&upscaled_4x_nchw[s_base + y * pad_w..s_base + y * pad_w + crop_w]);
            }
        }
        buf
    };

    let fitted_f32 = if (crop_w, crop_h) == fitted {
        cropped
    } else if fit_w < crop_w {
        strassen_media::resize::resize_area_chw_f32(&cropped, 3, crop_h, crop_w, fit_h, fit_w)
            .map_err(|e| Error::Config(e.to_string()))?
    } else {
        resize_bicubic_chw_f32_par(&cropped, 3, crop_h, crop_w, fit_h, fit_w)
    };

    let mut rgb = vec![0u8; canvas.0 * canvas.1 * 3];
    let left = (canvas.0 - fit_w) / 2;
    let top = (canvas.1 - fit_h) / 2;
    let plane = fit_h * fit_w;
    let row_bytes = canvas.0 * 3;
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

/// End-to-end streaming RelayVSR video super-resolution pipeline (`WanVSR` -> `FlashVSR`) on
/// `strassen::author` + `strassen::exec::CudaExecBackend`.
#[derive(Debug)]
pub struct RelayVsrPipeline {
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
    /// Load both `WanVSR` (834 tensors) and `FlashVSR` (200 tensors) through `WeightLoader`s on CPU.
    pub fn load(
        wan_loader: &WeightLoader,
        flash_loader: &WeightLoader,
        config: &RelayVsrConfig,
        dtype: DType,
    ) -> Result<Self> {
        let engine = Engine::cpu(SmArch::Sm120);
        Self::load_on_engine(engine, wan_loader, flash_loader, config, dtype)
    }

    /// Load both `WanVSR` and `FlashVSR` bound to `engine` and `dtype`.
    pub fn load_on_engine(
        engine: Arc<Engine>,
        wan_loader: &WeightLoader,
        flash_loader: &WeightLoader,
        config: &RelayVsrConfig,
        dtype: DType,
    ) -> Result<Self> {
        validate_pipeline_dtype(dtype)?;
        config.validate()?;
        let wan = WanVsr::load_on_engine(Arc::clone(&engine), wan_loader, &config.wan, dtype)?;
        let flash = FlashVsr::load_on_engine(engine, flash_loader, &config.flash, dtype)?;
        Ok(Self { wan, flash, dtype })
    }

    /// Load both `WanVSR` and `FlashVSR` directly from TensorFS [`Checkpoint`] components
    /// (works on both CPU and CUDA with zero `#[cfg(feature = "cuda")]`).
    pub fn from_checkpoints(
        engine: Arc<Engine>,
        wan_checkpoint: Arc<Checkpoint>,
        wan_component: &str,
        flash_checkpoint: Arc<Checkpoint>,
        flash_component: &str,
        dtype: DType,
    ) -> Result<Self> {
        validate_pipeline_dtype(dtype)?;
        let wan = WanVsr::from_checkpoint(Arc::clone(&engine), wan_checkpoint, wan_component, dtype)?;
        let flash = FlashVsr::from_checkpoint(engine, flash_checkpoint, flash_component, dtype)?;
        let cfg = RelayVsrConfig {
            wan: wan.config.clone(),
            flash: flash.config.clone(),
        };
        cfg.validate()?;
        Ok(Self { wan, flash, dtype })
    }

    /// Construct a deterministic synthetic `RelayVsrPipeline` for offline & parity testing.
    pub fn synthetic(
        engine: Arc<Engine>,
        config: &RelayVsrConfig,
        wan_seed: u64,
        flash_seed: u64,
        dtype: DType,
    ) -> Result<Self> {
        validate_pipeline_dtype(dtype)?;
        config.validate()?;
        let wan = WanVsr::synthetic(Arc::clone(&engine), &config.wan, wan_seed, dtype)?;
        let flash = FlashVsr::synthetic(engine, &config.flash, flash_seed, dtype)?;
        Ok(Self { wan, flash, dtype })
    }

    /// Release ephemeral arenas and staging buffers across both `WanVSR` and `FlashVSR`.
    pub fn clear_ephemera(&mut self) {
        self.wan.drain_ephemeral();
        self.flash.drain_ephemeral();
    }

    /// Generate and prime one keyframe condition from a padded LR frame `[1, 3, pad_h, pad_w]`:
    /// `bilinear_4x` -> `WanVSR::keyframe` (updating `ring`) -> `FlashVSR::condition`.
    pub fn make_keyframe_condition(
        &mut self,
        padded_frame_f32: &[f32],
        pad_h: usize,
        pad_w: usize,
        ring: &mut KvRingCache,
        rng: &mut DeterministicNoiseRng,
    ) -> Result<FlashCondition> {
        let h4 = pad_h
            .checked_mul(4)
            .ok_or_else(|| Error::Config("RelayVsrPipeline 4x height overflow".into()))?;
        let w4 = pad_w
            .checked_mul(4)
            .ok_or_else(|| Error::Config("RelayVsrPipeline 4x width overflow".into()))?;
        let lh = h4 / 16;
        let lw = w4 / 16;
        let noise_numel = self
            .wan
            .config
            .in_channels
            .checked_mul(lh)
            .and_then(|v| v.checked_mul(lw))
            .ok_or_else(|| Error::Config("RelayVsrPipeline noise numel overflow".into()))?;
        let noise_vals = rng.next_gaussian_vec(noise_numel);
        let upsampled_4x = bilinear_upsample_2d_f32(padded_frame_f32, [1, 3, pad_h, pad_w], h4, w4)?;
        let key_latent = self.wan.keyframe(
            &upsampled_4x,
            [1, 3, h4, w4],
            &noise_vals,
            [1, self.wan.config.in_channels, lh, lw],
            ring,
        )?;
        self.flash
            .condition(&key_latent, [1, self.wan.config.out_channels, lh, lw])
    }

    /// Streaming variant of [`Self::upscale_rgb_frames`]: invokes `on_frame` inline for each
    /// finished `canvas`-sized [`RgbFrame`] as soon as it is decoded so callers can overlap
    /// H.264/MP4 encoding on CPU with `FlashVSR` decoding and keep progress heartbeats live.
    ///
    /// Returns `(keyframes_generated, warnings)`.
    pub fn upscale_rgb_frames_streaming<F>(
        &mut self,
        frames: &[RgbFrame],
        options: &UpscaleOptions,
        cancel: Option<&AtomicBool>,
        mut on_frame: F,
    ) -> Result<(usize, Vec<String>)>
    where
        F: FnMut(RgbFrame) -> Result<()>,
    {
        options.validate()?;
        if frames.is_empty() {
            return Ok((0, Vec::new()));
        }
        let check_cancel = || -> Result<()> {
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                Err(Error::Cancelled)
            } else {
                Ok(())
            }
        };
        check_cancel()?;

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

        let (fitted, canvas) =
            output_sizes(src_w, src_h, options.resolution, options.aspect_ratio)?;
        if fitted.0 <= src_w && fitted.1 <= src_h && canvas == fitted {
            for f in frames {
                check_cancel()?;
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

        let mut rng = DeterministicNoiseRng::new(options.seed);
        let mut ring = self.wan.new_ring()?;
        let mut keyframes_generated = 0usize;

        let (frame0_f32, pad_h, pad_w) = frame_rgb8_to_padded_f32(&frames[0])?;
        let mut start_idx = 0usize;
        let mut start_cond =
            self.make_keyframe_condition(&frame0_f32, pad_h, pad_w, &mut ring, &mut rng)?;
        drop(frame0_f32);
        keyframes_generated += 1;

        let stride = options.window_size - 1;
        let mut pending_indices: Vec<usize> = Vec::with_capacity(stride);
        let mut is_first_window = true;

        for idx in 1..frames.len() {
            check_cancel()?;
            pending_indices.push(idx);
            if pending_indices.len() == stride {
                let end_idx = *pending_indices.last().expect("non-empty pending_indices");
                let (end_f32, eh, ew) = frame_rgb8_to_padded_f32(&frames[end_idx])?;
                let end_cond =
                    self.make_keyframe_condition(&end_f32, eh, ew, &mut ring, &mut rng)?;
                keyframes_generated += 1;
                self.decode_window_inline(
                    frames,
                    start_idx,
                    &pending_indices,
                    &start_cond,
                    &end_cond,
                    is_first_window,
                    src_w,
                    src_h,
                    fitted,
                    canvas,
                    cancel,
                    &mut on_frame,
                )?;
                is_first_window = false;
                start_idx = end_idx;
                start_cond = end_cond;
                pending_indices.clear();
            }
        }

        if !pending_indices.is_empty() || is_first_window {
            check_cancel()?;
            let end_cond = if let Some(&end_idx) = pending_indices.last() {
                keyframes_generated += 1;
                let (end_f32, eh, ew) = frame_rgb8_to_padded_f32(&frames[end_idx])?;
                self.make_keyframe_condition(&end_f32, eh, ew, &mut ring, &mut rng)?
            } else {
                start_cond.clone()
            };
            self.decode_window_inline(
                frames,
                start_idx,
                &pending_indices,
                &start_cond,
                &end_cond,
                is_first_window,
                src_w,
                src_h,
                fitted,
                canvas,
                cancel,
                &mut on_frame,
            )?;
        }

        ring.clear();
        Ok((keyframes_generated, Vec::new()))
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_window_inline<F>(
        &mut self,
        frames: &[RgbFrame],
        start_idx: usize,
        pending_indices: &[usize],
        start_cond: &FlashCondition,
        end_cond: &FlashCondition,
        is_first_window: bool,
        src_w: usize,
        src_h: usize,
        fitted: (usize, usize),
        canvas: (usize, usize),
        cancel: Option<&AtomicBool>,
        on_frame: &mut F,
    ) -> Result<()>
    where
        F: FnMut(RgbFrame) -> Result<()>,
    {
        let total_in_window = 1 + pending_indices.len();
        let mut history = FlashHistory::empty();
        for offset in 0..total_in_window {
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                return Err(Error::Cancelled);
            }
            let frame_idx = if offset == 0 {
                start_idx
            } else {
                pending_indices[offset - 1]
            };
            let (padded_f32, pad_h, pad_w) = frame_rgb8_to_padded_f32(&frames[frame_idx])?;
            let (upscaled_4x, next_hist) = self.flash.decode(
                &padded_f32,
                [1, 3, pad_h, pad_w],
                start_cond,
                end_cond,
                &history,
            )?;
            history = next_hist;
            if !(offset == 0 && !is_first_window) {
                let rgb = finish_frame_to_rgb8(
                    &upscaled_4x,
                    pad_h * 4,
                    pad_w * 4,
                    src_w,
                    src_h,
                    fitted,
                    canvas,
                )?;
                on_frame(rgb)?;
            }
        }
        Ok(())
    }

    /// End-to-end RGB8 streaming video super-resolution (`1080p` / `1440p` / `2160p`), matching
    /// `relayvsr::__init__::upscale` (including resolution bypass warning when already large enough).
    pub fn upscale_rgb_frames(
        &mut self,
        frames: &[RgbFrame],
        options: &UpscaleOptions,
    ) -> Result<UpscaleResult> {
        let mut finished: Vec<RgbFrame> = Vec::with_capacity(frames.len());
        let (keyframes_generated, warnings) =
            self.upscale_rgb_frames_streaming(frames, options, None, |rgb| {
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
