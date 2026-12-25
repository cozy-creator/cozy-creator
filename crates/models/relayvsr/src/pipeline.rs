//! End-to-end streaming RelayVSR video super-resolution pipeline (`1080p` / `1440p` / `2160p`)
//! on `strassen::prelude::*` `Request<'r>`.

use std::sync::OnceLock;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use strassen::diffusion::{bf16_bits_to_f32, f32_to_bf16_bits};
use strassen::prelude::*;
use strassen::{Error, Result};

use crate::config::{FRAME_STRIDE, RelayVsrConfig, WAN_LQ_UNSHUFFLE_FACTOR};
use crate::flash_vsr::{
    FlashCondition, FlashDecodeOutputMode, FlashHistory, FlashRopeCache, flash_condition_forward,
    flash_decode_forward,
};
use crate::wan_vsr::{
    WanKvRing, WanStaticPromptState, select_wan_kv_ring_storage_mode, wan_keyframe_forward,
    wan_precompute_static_prompt,
};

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
    #[inline]
    pub const fn to_tier(self) -> strassen_media::ResolutionTier {
        match self {
            Self::Hd1080p => strassen_media::ResolutionTier::R1080p,
            Self::Qhd1440p => strassen_media::ResolutionTier::R1440p,
            Self::Uhd2160p => strassen_media::ResolutionTier::R2160p,
        }
    }

    #[inline]
    pub const fn edge(self) -> usize {
        self.canvas_size().1
    }

    #[inline]
    pub const fn canvas_size(self) -> (usize, usize) {
        self.to_tier().canvas()
    }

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
    Custom(u32, u32),
}

/// Options controlling streaming RelayVSR upscaling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpscaleOptions {
    pub resolution: Resolution,
    pub aspect_ratio: Option<AspectRatio>,
    pub window_size: usize,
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

/// Result of end-to-end [`upscale_rgb_frames`].
#[derive(Debug, Clone)]
pub struct UpscaleResult {
    pub frames: Vec<RgbFrame>,
    pub warnings: Vec<String>,
    pub keyframes_generated: usize,
}

/// Deterministic zero-dependency Gaussian PRNG (`SplitMix64` + Box-Muller) for keyframe noise.
#[derive(Debug, Clone)]
pub struct DeterministicNoiseRng {
    state: u64,
    spare: Option<f32>,
}

impl DeterministicNoiseRng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed,
            spare: None,
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_uniform_open01(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        u.max(1e-12)
    }

    pub fn next_gaussian(&mut self) -> f32 {
        if let Some(s) = self.spare.take() {
            return s;
        }
        let u1 = self.next_uniform_open01();
        let u2 = self.next_uniform_open01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f64::consts::TAU * u2;
        self.spare = Some((r * theta.sin()) as f32);
        (r * theta.cos()) as f32
    }

    pub fn next_gaussian_vec(&mut self, len: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.next_gaussian());
        }
        out
    }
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

fn rgb8_to_f32_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| std::array::from_fn(|v| (v as f32) / 127.5 - 1.0))
}

fn rgb8_to_bf16_lut() -> &'static [[u8; 2]; 256] {
    static LUT: OnceLock<[[u8; 2]; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        std::array::from_fn(|v| f32_to_bf16_bits((v as f32) / 127.5 - 1.0).to_le_bytes())
    })
}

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

/// Edge-replicate pad an [`RgbFrame`] to multiples of [`FRAME_STRIDE`] (`8`) and normalize into a
/// NCHW `[1, 3, h_pad, w_pad]` [`HostTensor`] in `[-1.0, 1.0]` (`x / 127.5 - 1.0`).
pub fn frame_rgb8_to_padded_host_tensor(
    frame: &RgbFrame,
    dtype: DType,
) -> AuthorResult<HostTensor> {
    let w = frame.width;
    let h = frame.height;
    if w == 0 || h == 0 {
        return Err(AuthorError::InvalidShape {
            op: "frame_rgb8_to_padded_host_tensor".into(),
            detail: format!("requires positive dimensions, got ({w}, {h})"),
        });
    }
    let expected_rgb = w * h * 3;
    if frame.rgb.len() != expected_rgb {
        return Err(AuthorError::InvalidShape {
            op: "frame_rgb8_to_padded_host_tensor".into(),
            detail: format!("rgb length {} != {expected_rgb}", frame.rgb.len()),
        });
    }
    let pad_w = (FRAME_STRIDE - (w % FRAME_STRIDE)) % FRAME_STRIDE;
    let pad_h = (FRAME_STRIDE - (h % FRAME_STRIDE)) % FRAME_STRIDE;
    let out_w = w + pad_w;
    let out_h = h + pad_h;
    let plane = out_h * out_w;
    let total = plane * 3;

    match dtype {
        DType::Bf16 => {
            let plane_bytes = plane * 2;
            let row_bytes = out_w * 2;
            let lut = rgb8_to_bf16_lut();
            let mut bytes = vec![0u8; total * 2];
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
            HostTensor::from_raw(
                TensorDesc::new(vec![1, 3, out_h, out_w], DType::Bf16, Layout::Nchw),
                bytes,
            )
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
            Ok(HostTensor::from_f32(&data, vec![1, 3, out_h, out_w])?.with_layout(Layout::Nchw))
        }
        other => Err(AuthorError::Unsupported {
            op: "frame_rgb8_to_padded_host_tensor".into(),
            detail: format!("RelayVSR only supports BF16 and F32 activations, got {other}"),
        }),
    }
}

/// Convert a finished GPU output tensor (either `[1, fit_h, fit_w, 3]` HWC when `fitted.0 >= crop_w`
/// or `[1, 3, crop_h, crop_w]` NCHW when `fitted.0 < crop_w` requiring host Rayon area downscaling)
/// into a centered black `canvas` [`RgbFrame`].
pub async fn finish_frame_to_rgb8<'r>(
    req: &mut Request<'r>,
    tensor: &Tensor<'r>,
    output_mode: FlashDecodeOutputMode,
    fitted: (usize, usize),
    canvas: (usize, usize),
) -> AuthorResult<RgbFrame> {
    let host = req.readback(tensor).await?;
    let (fit_w, fit_h) = fitted;

    match output_mode {
        FlashDecodeOutputMode::CropBicubicHwc { .. } => {
            if host.dtype() == DType::Bf16 {
                let raw = host.bytes();
                let lut = bf16_to_rgb8_lut();
                let mut rgb = vec![0u8; canvas.0 * canvas.1 * 3];
                let left = (canvas.0 - fit_w) / 2;
                let top = (canvas.1 - fit_h) / 2;
                let dst_row_bytes = canvas.0 * 3;
                let src_row_bytes = fit_w * 3 * 2;
                rgb[top * dst_row_bytes..(top + fit_h) * dst_row_bytes]
                    .par_chunks_mut(dst_row_bytes)
                    .zip(raw.par_chunks_exact(src_row_bytes))
                    .for_each(|(dst_row, src_row)| {
                        let dst_slice = &mut dst_row[left * 3..(left + fit_w) * 3];
                        for (d, pair) in dst_slice.iter_mut().zip(src_row.as_chunks::<2>().0) {
                            *d = lut[u16::from_le_bytes(*pair) as usize];
                        }
                    });
                RgbFrame::new(canvas.0, canvas.1, rgb).map_err(AuthorError::Strassen)
            } else {
                let vals = host.to_f32()?;
                let mut rgb = vec![0u8; canvas.0 * canvas.1 * 3];
                let left = (canvas.0 - fit_w) / 2;
                let top = (canvas.1 - fit_h) / 2;
                let dst_row_bytes = canvas.0 * 3;
                let src_row_elems = fit_w * 3;
                rgb[top * dst_row_bytes..(top + fit_h) * dst_row_bytes]
                    .par_chunks_mut(dst_row_bytes)
                    .zip(vals.par_chunks_exact(src_row_elems))
                    .for_each(|(dst_row, src_row)| {
                        let dst_slice = &mut dst_row[left * 3..(left + fit_w) * 3];
                        for (d, &v) in dst_slice.iter_mut().zip(src_row.iter()) {
                            *d = ((v + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8;
                        }
                    });
                RgbFrame::new(canvas.0, canvas.1, rgb).map_err(AuthorError::Strassen)
            }
        }
        FlashDecodeOutputMode::CropOnlyNchw { crop_h, crop_w } => {
            let crop_f32 = if host.dtype() == DType::Bf16 {
                let raw = host.bytes();
                let n = raw.len() / 2;
                let mut out = vec![0.0f32; n];
                out.par_chunks_mut(4096)
                    .zip(raw.par_chunks_exact(4096 * 2))
                    .for_each(|(dst, src)| {
                        for (d, pair) in dst.iter_mut().zip(src.as_chunks::<2>().0) {
                            *d = bf16_bits_to_f32(u16::from_le_bytes(*pair));
                        }
                    });
                let rem = (n / 4096) * 4096;
                for (d, pair) in out[rem..].iter_mut().zip(raw[rem * 2..].as_chunks::<2>().0) {
                    *d = bf16_bits_to_f32(u16::from_le_bytes(*pair));
                }
                out
            } else {
                host.to_f32()?
            };
            let fitted_f32 = strassen_media::resize::resize_area_chw_f32(
                &crop_f32, 3, crop_h, crop_w, fit_h, fit_w,
            )
            .map_err(|e| AuthorError::Strassen(Error::Config(e.to_string())))?;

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
                        dst_slice[d + 1] =
                            ((g_plane[s] + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8;
                        dst_slice[d + 2] =
                            ((b_plane[s] + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8;
                    }
                });
            RgbFrame::new(canvas.0, canvas.1, rgb).map_err(AuthorError::Strassen)
        }
        other => Err(AuthorError::InvalidOp {
            op: "finish_frame_to_rgb8".into(),
            detail: format!("unexpected output_mode {other:?}"),
        }),
    }
}

#[allow(clippy::too_many_arguments)]
async fn make_keyframe_condition<'r>(
    req: &mut Request<'r>,
    cfg: &RelayVsrConfig,
    static_state: &WanStaticPromptState<'r>,
    padded_frame: &Tensor<'r>,
    dtype: DType,
    ring: &mut WanKvRing<'r>,
    flash_rope_cache: &mut FlashRopeCache<'r>,
    rng: &mut DeterministicNoiseRng,
) -> AuthorResult<FlashCondition<'r>> {
    let sh = padded_frame.shape();
    let [batch, _, h, w] = [sh[0], sh[1], sh[2], sh[3]];
    let h4 = h * 4;
    let w4 = w * 4;
    let lh = h4 / WAN_LQ_UNSHUFFLE_FACTOR;
    let lw = w4 / WAN_LQ_UNSHUFFLE_FACTOR;

    let upsampled_4x = req
        .compute(padded_frame, move |ops, f_v| {
            ops.interpolate_2d_bilinear(f_v, h4, w4, false)
        })
        .await?;
    let noise_vals = rng.next_gaussian_vec(batch * cfg.wan.in_channels * lh * lw);
    let noise = req
        .import(
            HostTensor::from_f32_as(&noise_vals, [batch, cfg.wan.in_channels, lh, lw], dtype)?
                .with_layout(Layout::Nchw),
        )
        .await?;

    let latent = wan_keyframe_forward(req, &cfg.wan, static_state, &upsampled_4x, &noise, ring)
        .await?;
    drop(upsampled_4x);
    drop(noise);
    flash_condition_forward(req, &cfg.flash, &latent, flash_rope_cache).await
}

/// Streaming end-to-end RelayVSR video super-resolution (`WanVSR` -> `FlashVSR`), invoking
/// `on_frame` inline for each finished `canvas`-sized [`RgbFrame`] as soon as it is decoded.
pub async fn upscale_rgb_frames_streaming<F>(
    req: &mut Request<'_>,
    cfg: &RelayVsrConfig,
    frames: &[RgbFrame],
    options: &UpscaleOptions,
    dtype: DType,
    mut on_frame: F,
) -> AuthorResult<(usize, Vec<String>)>
where
    F: FnMut(RgbFrame) -> AuthorResult<()>,
{
    cfg.validate().map_err(AuthorError::Strassen)?;
    options.validate().map_err(AuthorError::Strassen)?;
    if frames.is_empty() {
        return Ok((0, Vec::new()));
    }
    let src_w = frames[0].width;
    let src_h = frames[0].height;
    let expected_rgb = src_w * src_h * 3;
    for (idx, f) in frames.iter().enumerate() {
        if f.width != src_w || f.height != src_h || f.rgb.len() != expected_rgb {
            return Err(AuthorError::InvalidShape {
                op: "upscale_rgb_frames_streaming".into(),
                detail: format!(
                    "frame {idx} size ({}, {}) / len {} mismatches first frame ({src_w}, {src_h})",
                    f.width,
                    f.height,
                    f.rgb.len()
                ),
            });
        }
    }

    let (fitted, canvas) =
        output_sizes(src_w, src_h, options.resolution, options.aspect_ratio)
            .map_err(AuthorError::Strassen)?;
    if fitted.0 <= src_w && fitted.1 <= src_h && canvas == fitted {
        for f in frames {
            req.check_cancelled()?;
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

    let crop_h = src_h * 4;
    let crop_w = src_w * 4;
    let emit_mode = if fitted.0 >= crop_w {
        FlashDecodeOutputMode::CropBicubicHwc {
            crop_h,
            crop_w,
            fit_h: fitted.1,
            fit_w: fitted.0,
        }
    } else {
        FlashDecodeOutputMode::CropOnlyNchw { crop_h, crop_w }
    };

    let pad_w = src_w.div_ceil(FRAME_STRIDE) * FRAME_STRIDE;
    let pad_h = src_h.div_ceil(FRAME_STRIDE) * FRAME_STRIDE;
    let lh = (pad_h * 4) / WAN_LQ_UNSHUFFLE_FACTOR;
    let lw = (pad_w * 4) / WAN_LQ_UNSHUFFLE_FACTOR;
    let ph = lh / cfg.wan.patch_size[1];
    let pw = lw / cfg.wan.patch_size[2];
    let vram_budget_bytes = req.memory_phase(MemoryPhase::Inspect).vram_budget_bytes;
    let storage_mode = select_wan_kv_ring_storage_mode(
        &cfg.wan,
        cfg.wan.ring_keyframes,
        1,
        ph,
        pw,
        dtype,
        vram_budget_bytes,
    );

    let static_state = wan_precompute_static_prompt(req, &cfg.wan, 1, dtype).await?;
    let mut ring = WanKvRing::new(cfg.wan.ring_keyframes, storage_mode)?;
    let mut flash_rope_cache = FlashRopeCache::new();
    let mut rng = DeterministicNoiseRng::new(options.seed);
    let mut keyframes_generated = 0usize;

    let frame0 = req
        .import(frame_rgb8_to_padded_host_tensor(&frames[0], dtype)?)
        .await?;
    let mut start_idx = 0usize;
    let mut start_cond = make_keyframe_condition(
        req,
        cfg,
        &static_state,
        &frame0,
        dtype,
        &mut ring,
        &mut flash_rope_cache,
        &mut rng,
    )
    .await?;
    drop(frame0);
    keyframes_generated += 1;

    let stride = options.window_size - 1;
    let mut pending_indices: Vec<usize> = Vec::with_capacity(stride);
    let mut is_first_window = true;
    let mut window_idx = 0usize;
    let total_windows = frames.len().saturating_sub(1).div_ceil(stride).max(1);

    for idx in 1..frames.len() {
        req.check_cancelled()?;
        pending_indices.push(idx);
        if pending_indices.len() == stride {
            let end_idx = *pending_indices.last().expect("non-empty pending_indices");
            let end_frame = req
                .import(frame_rgb8_to_padded_host_tensor(&frames[end_idx], dtype)?)
                .await?;
            let end_cond = make_keyframe_condition(
                req,
                cfg,
                &static_state,
                &end_frame,
                dtype,
                &mut ring,
                &mut flash_rope_cache,
                &mut rng,
            )
            .await?;
            drop(end_frame);
            keyframes_generated += 1;

            let mut history = FlashHistory::empty();
            let total_in_window = 1 + pending_indices.len();
            for offset in 0..total_in_window {
                req.check_cancelled()?;
                let f_idx = if offset == 0 {
                    start_idx
                } else {
                    pending_indices[offset - 1]
                };
                let should_emit = !(offset == 0 && !is_first_window);
                let mode = if should_emit {
                    emit_mode
                } else {
                    FlashDecodeOutputMode::HistoryOnly
                };
                let frame_t = req
                    .import(frame_rgb8_to_padded_host_tensor(&frames[f_idx], dtype)?)
                    .await?;
                let (out_t, next_hist) = flash_decode_forward(
                    req,
                    &cfg.flash,
                    &frame_t,
                    &start_cond,
                    &end_cond,
                    &history,
                    mode,
                    &mut flash_rope_cache,
                )
                .await?;
                drop(frame_t);
                history = next_hist;
                if let Some(t) = out_t {
                    let rgb = finish_frame_to_rgb8(req, &t, mode, fitted, canvas).await?;
                    drop(t);
                    on_frame(rgb)?;
                }
            }

            let _ = req.maybe_yield(window_idx, total_windows)?;
            window_idx += 1;
            is_first_window = false;
            start_idx = end_idx;
            start_cond = end_cond;
            pending_indices.clear();
        }
    }

    if !pending_indices.is_empty() || is_first_window {
        let end_cond = if let Some(&end_idx) = pending_indices.last() {
            keyframes_generated += 1;
            let end_frame = req
                .import(frame_rgb8_to_padded_host_tensor(&frames[end_idx], dtype)?)
                .await?;
            let cond = make_keyframe_condition(
                req,
                cfg,
                &static_state,
                &end_frame,
                dtype,
                &mut ring,
                &mut flash_rope_cache,
                &mut rng,
            )
            .await?;
            drop(end_frame);
            cond
        } else {
            start_cond.clone()
        };

        let mut history = FlashHistory::empty();
        let total_in_window = 1 + pending_indices.len();
        for offset in 0..total_in_window {
            req.check_cancelled()?;
            let f_idx = if offset == 0 {
                start_idx
            } else {
                pending_indices[offset - 1]
            };
            let should_emit = !(offset == 0 && !is_first_window);
            let mode = if should_emit {
                emit_mode
            } else {
                FlashDecodeOutputMode::HistoryOnly
            };
            let frame_t = req
                .import(frame_rgb8_to_padded_host_tensor(&frames[f_idx], dtype)?)
                .await?;
            let (out_t, next_hist) = flash_decode_forward(
                req,
                &cfg.flash,
                &frame_t,
                &start_cond,
                &end_cond,
                &history,
                mode,
                &mut flash_rope_cache,
            )
            .await?;
            drop(frame_t);
            history = next_hist;
            if let Some(t) = out_t {
                let rgb = finish_frame_to_rgb8(req, &t, mode, fitted, canvas).await?;
                drop(t);
                on_frame(rgb)?;
            }
        }
    }

    Ok((keyframes_generated, Vec::new()))
}

/// End-to-end RGB8 streaming video super-resolution collecting all finished frames.
pub async fn upscale_rgb_frames(
    req: &mut Request<'_>,
    cfg: &RelayVsrConfig,
    frames: &[RgbFrame],
    options: &UpscaleOptions,
    dtype: DType,
) -> AuthorResult<UpscaleResult> {
    let mut finished = Vec::with_capacity(frames.len());
    let (keyframes_generated, warnings) =
        upscale_rgb_frames_streaming(req, cfg, frames, options, dtype, |rgb| {
            finished.push(rgb);
            Ok(())
        })
        .await?;
    Ok(UpscaleResult {
        frames: finished,
        warnings,
        keyframes_generated,
    })
}
