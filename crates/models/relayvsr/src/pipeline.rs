//! End-to-end streaming RelayVSR video super-resolution pipeline (`1080p` / `1440p` / `2160p`)
//! on `strassen::prelude::*` `Request<'r>`.

use std::sync::OnceLock;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use strassen::diffusion::{bf16_bits_to_f32, f32_to_bf16_bits};
use strassen::prelude::*;
use strassen::{Error, Result};
use strassen_media::aspect::{ResolutionTier, fit_video_canvas};
use strassen_media::image::RgbImage;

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

/// Options controlling streaming RelayVSR upscaling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpscaleOptions {
    pub resolution: ResolutionTier,
    pub aspect_ratio: Option<(u32, u32)>,
    pub window_size: usize,
    pub seed: u64,
}

impl Default for UpscaleOptions {
    fn default() -> Self {
        Self {
            resolution: ResolutionTier::R1080p,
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

/// Result of end-to-end [`upscale_rgb_frames`].
#[derive(Debug, Clone)]
pub struct UpscaleResult {
    pub frames: Vec<RgbImage>,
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

#[inline]
fn f32_norm_to_rgb8(v: f32) -> u8 {
    ((v + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8
}

fn bf16_to_rgb8_lut() -> &'static [u8; 65536] {
    static LUT: OnceLock<Box<[u8; 65536]>> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = vec![0u8; 65536];
        for (bits, slot) in table.iter_mut().enumerate() {
            *slot = f32_norm_to_rgb8(bf16_bits_to_f32(bits as u16));
        }
        table
            .into_boxed_slice()
            .try_into()
            .expect("65536-byte BF16->RGB8 LUT")
    })
}

fn fill_padded_rgb_planes<T: Copy>(
    rgb: &[u8],
    w: usize,
    h: usize,
    out_w: usize,
    out_h: usize,
    lut: &[T; 256],
    dst: &mut [T],
) {
    let plane = out_h * out_w;
    let (r_plane, gb_planes) = dst.split_at_mut(plane);
    let (g_plane, b_plane) = gb_planes.split_at_mut(plane);
    let src_row_bytes = w * 3;
    let pad_w = out_w - w;
    for y in 0..h {
        let src_row = &rgb[y * src_row_bytes..(y + 1) * src_row_bytes];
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
    if out_h > h {
        let last_off = (h - 1) * out_w;
        for plane_buf in [r_plane, g_plane, b_plane] {
            let (head, tail) = plane_buf.split_at_mut(h * out_w);
            let last_row = &head[last_off..last_off + out_w];
            for dst_row in tail.chunks_exact_mut(out_w) {
                dst_row.copy_from_slice(last_row);
            }
        }
    }
}

fn letterbox_rows_to_rgb8<F>(
    fitted: (usize, usize),
    canvas: (usize, usize),
    fill_row: F,
) -> AuthorResult<RgbImage>
where
    F: Fn(usize, &mut [u8]) + Sync,
{
    let (fit_w, fit_h) = fitted;
    let mut rgb = vec![0u8; canvas.0 * canvas.1 * 3];
    let left = (canvas.0 - fit_w) / 2;
    let top = (canvas.1 - fit_h) / 2;
    let dst_row_bytes = canvas.0 * 3;
    rgb[top * dst_row_bytes..(top + fit_h) * dst_row_bytes]
        .par_chunks_mut(dst_row_bytes)
        .enumerate()
        .for_each(|(y, dst_row)| {
            fill_row(y, &mut dst_row[left * 3..(left + fit_w) * 3]);
        });
    RgbImage::new(canvas.0, canvas.1, rgb)
        .map_err(|e| AuthorError::Strassen(Error::Config(e.to_string())))
}

/// Edge-replicate pad an [`RgbImage`] to multiples of [`FRAME_STRIDE`] (`8`) and normalize into a
/// NCHW `[1, 3, h_pad, w_pad]` [`HostTensor`] in `[-1.0, 1.0]` (`x / 127.5 - 1.0`).
pub fn frame_rgb8_to_padded_host_tensor(
    frame: &RgbImage,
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
    if frame.data.len() != expected_rgb {
        return Err(AuthorError::InvalidShape {
            op: "frame_rgb8_to_padded_host_tensor".into(),
            detail: format!("rgb length {} != {expected_rgb}", frame.data.len()),
        });
    }
    let pad_w = (FRAME_STRIDE - (w % FRAME_STRIDE)) % FRAME_STRIDE;
    let pad_h = (FRAME_STRIDE - (h % FRAME_STRIDE)) % FRAME_STRIDE;
    let out_w = w + pad_w;
    let out_h = h + pad_h;
    let total = out_h * out_w * 3;

    match dtype {
        DType::Bf16 => {
            let mut bytes = vec![0u8; total * 2];
            fill_padded_rgb_planes(
                &frame.data,
                w,
                h,
                out_w,
                out_h,
                rgb8_to_bf16_lut(),
                bytes.as_chunks_mut::<2>().0,
            );
            HostTensor::from_raw(
                TensorDesc::new(vec![1, 3, out_h, out_w], DType::Bf16, Layout::Nchw),
                bytes,
            )
        }
        DType::F32 => {
            let mut data = vec![0.0f32; total];
            fill_padded_rgb_planes(
                &frame.data,
                w,
                h,
                out_w,
                out_h,
                rgb8_to_f32_lut(),
                &mut data,
            );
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
/// into a centered black `canvas` [`RgbImage`].
pub async fn finish_frame_to_rgb8<'r>(
    req: &mut Request<'r>,
    tensor: &Tensor<'r>,
    output_mode: FlashDecodeOutputMode,
    fitted: (usize, usize),
    canvas: (usize, usize),
) -> AuthorResult<RgbImage> {
    let host = req.readback(tensor).await?;
    let (fit_w, fit_h) = fitted;

    match output_mode {
        FlashDecodeOutputMode::CropBicubicHwc { .. } => {
            if host.dtype() == DType::Bf16 {
                let raw = host.bytes();
                let lut = bf16_to_rgb8_lut();
                let src_row_bytes = fit_w * 3 * 2;
                letterbox_rows_to_rgb8(fitted, canvas, |y, dst_slice| {
                    let src_row = &raw[y * src_row_bytes..(y + 1) * src_row_bytes];
                    for (d, pair) in dst_slice.iter_mut().zip(src_row.as_chunks::<2>().0) {
                        *d = lut[u16::from_le_bytes(*pair) as usize];
                    }
                })
            } else {
                let vals = host.to_f32()?;
                let src_row_elems = fit_w * 3;
                letterbox_rows_to_rgb8(fitted, canvas, |y, dst_slice| {
                    let src_row = &vals[y * src_row_elems..(y + 1) * src_row_elems];
                    for (d, &v) in dst_slice.iter_mut().zip(src_row.iter()) {
                        *d = f32_norm_to_rgb8(v);
                    }
                })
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

            let plane = fit_h * fit_w;
            let r_plane = &fitted_f32[0..plane];
            let g_plane = &fitted_f32[plane..2 * plane];
            let b_plane = &fitted_f32[2 * plane..3 * plane];
            letterbox_rows_to_rgb8(fitted, canvas, |y, dst_slice| {
                let src_row = y * fit_w;
                for x in 0..fit_w {
                    let s = src_row + x;
                    let d = x * 3;
                    dst_slice[d] = f32_norm_to_rgb8(r_plane[s]);
                    dst_slice[d + 1] = f32_norm_to_rgb8(g_plane[s]);
                    dst_slice[d + 2] = f32_norm_to_rgb8(b_plane[s]);
                }
            })
        }
        other => Err(AuthorError::InvalidOp {
            op: "finish_frame_to_rgb8".into(),
            detail: format!("unexpected output_mode {other:?}"),
        }),
    }
}

/// One streaming decode window `[start_idx ..= end_idx]` of the frames that [`Source`] holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StreamWindow {
    pub(crate) start_idx: usize,
    pub(crate) end_idx: usize,
    pub(crate) is_first: bool,
    pub(crate) is_full: bool,
}

impl StreamWindow {
    /// Ordered `(frame_idx, should_emit)` decode steps for this window.
    #[inline]
    pub(crate) fn frame_steps(self) -> impl Iterator<Item = (usize, bool)> {
        (self.start_idx..=self.end_idx)
            .map(move |f_idx| (f_idx, self.is_first || f_idx != self.start_idx))
    }

    /// Whether this window generates a new end keyframe (`false` only for single-frame input).
    #[inline]
    pub(crate) const fn needs_end_keyframe(self) -> bool {
        self.end_idx != self.start_idx
    }
}

/// The video's frames, read as the windows get to them: no more than one window of them is ever there.
pub(crate) struct Source<N> {
    /// The next frame, or `None` after the last.
    read: N,
    /// Those of the current window. Its last one is the first of the next.
    pub(crate) frames: Vec<RgbImage>,
    window_size: usize,
    begun: bool,
}

impl<N: FnMut() -> AuthorResult<Option<RgbImage>>> Source<N> {
    pub(crate) fn new(read: N, window_size: usize) -> Self {
        Self { read, frames: Vec::with_capacity(window_size), window_size, begun: false }
    }

    /// The next frame joins the window. All have the first one's size.
    pub(crate) fn read(&mut self) -> AuthorResult<bool> {
        let Some(frame) = (self.read)()? else { return Ok(false) };
        let (w, h) = self.frames.first().map_or((frame.width, frame.height), |first| (first.width, first.height));
        if (frame.width, frame.height) != (w, h) || frame.data.len() != w * h * 3 {
            return Err(AuthorError::InvalidShape {
                op: "upscale_rgb_frames_streaming".into(),
                detail: format!(
                    "a frame of ({}, {}) / len {} doesn't match the first one's ({w}, {h})",
                    frame.width,
                    frame.height,
                    frame.data.len()
                ),
            });
        }
        self.frames.push(frame);
        Ok(true)
    }

    /// The next window (`stride = window_size - 1`), or `None` once every frame had its turn.
    pub(crate) fn next_window(&mut self) -> AuthorResult<Option<StreamWindow>> {
        let is_first = !std::mem::replace(&mut self.begun, true);
        if !is_first {
            self.frames.drain(..self.frames.len() - 1);
        }
        while self.frames.len() < self.window_size && self.read()? {}
        if self.frames.is_empty() || !is_first && self.frames.len() == 1 {
            return Ok(None);
        }
        Ok(Some(StreamWindow {
            start_idx: 0,
            end_idx: self.frames.len() - 1,
            is_first,
            is_full: self.frames.len() == self.window_size,
        }))
    }
}

#[allow(clippy::too_many_arguments)]
async fn make_keyframe_condition<'r>(
    req: &mut Request<'r>,
    cfg: &RelayVsrConfig,
    static_state: &WanStaticPromptState<'r>,
    frame: &RgbImage,
    dtype: DType,
    ring: &mut WanKvRing<'r>,
    flash_rope_cache: &mut FlashRopeCache<'r>,
    rng: &mut DeterministicNoiseRng,
) -> AuthorResult<FlashCondition<'r>> {
    let padded_frame = req
        .import(frame_rgb8_to_padded_host_tensor(frame, dtype)?)
        .await?;
    let sh = padded_frame.shape();
    let [batch, _, h, w] = [sh[0], sh[1], sh[2], sh[3]];
    let h4 = h * 4;
    let w4 = w * 4;
    let lh = h4 / WAN_LQ_UNSHUFFLE_FACTOR;
    let lw = w4 / WAN_LQ_UNSHUFFLE_FACTOR;

    let upsampled_4x = req
        .compute(&padded_frame, move |ops, f_v| {
            ops.interpolate_2d_bilinear(f_v, h4, w4, false)
        })
        .await?;
    drop(padded_frame);
    let noise_vals = rng.next_gaussian_vec(batch * cfg.wan.in_channels * lh * lw);
    let noise = req
        .import(
            HostTensor::from_f32(&noise_vals, [batch, cfg.wan.in_channels, lh, lw])?
                .with_layout(Layout::Nchw),
        )
        .await?;

    let latent = wan_keyframe_forward(req, &cfg.wan, static_state, &upsampled_4x, &noise, ring)
        .await?;
    drop(upsampled_4x);
    drop(noise);
    flash_condition_forward(req, &cfg.flash, &latent, flash_rope_cache).await
}

#[allow(clippy::too_many_arguments)]
async fn decode_window<'r, F>(
    req: &mut Request<'r>,
    cfg: &RelayVsrConfig,
    frames: &[RgbImage],
    window: StreamWindow,
    start_cond: &FlashCondition<'r>,
    end_cond: &FlashCondition<'r>,
    dtype: DType,
    emit_mode: FlashDecodeOutputMode,
    fitted: (usize, usize),
    canvas: (usize, usize),
    flash_rope_cache: &mut FlashRopeCache<'r>,
    on_frame: &mut F,
) -> AuthorResult<()>
where
    F: FnMut(RgbImage) -> AuthorResult<()>,
{
    let mut history = FlashHistory::empty();
    for (f_idx, should_emit) in window.frame_steps() {
        req.check_cancelled()?;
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
            start_cond,
            end_cond,
            &history,
            mode,
            flash_rope_cache,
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
    Ok(())
}

/// Streaming end-to-end RelayVSR video super-resolution (`WanVSR` -> `FlashVSR`), invoking
/// `on_frame` inline for each finished `canvas`-sized [`RgbImage`] as soon as it is decoded. `next_frame` gives the source's
/// frames in order and `None` after the last; `expected_frames`, how many there should be, is only for the progress.
pub async fn upscale_rgb_frames_streaming<N, F>(
    req: &mut Request<'_>,
    cfg: &RelayVsrConfig,
    next_frame: N,
    expected_frames: usize,
    options: &UpscaleOptions,
    dtype: DType,
    mut on_frame: F,
) -> AuthorResult<(usize, Vec<String>)>
where
    N: FnMut() -> AuthorResult<Option<RgbImage>>,
    F: FnMut(RgbImage) -> AuthorResult<()>,
{
    cfg.validate().map_err(AuthorError::Strassen)?;
    options.validate().map_err(AuthorError::Strassen)?;
    let mut source = Source::new(next_frame, options.window_size);
    if !source.read()? {
        return Ok((0, Vec::new()));
    }
    let (src_w, src_h) = (source.frames[0].width, source.frames[0].height);

    let (fitted, canvas) = fit_video_canvas(
        src_w,
        src_h,
        options.resolution,
        options.aspect_ratio,
    )
    .map_err(|e| AuthorError::Strassen(Error::Config(e.to_string())))?;
    if fitted.0 <= src_w && fitted.1 <= src_h && canvas == fitted {
        while let Some(frame) = source.frames.pop() {
            req.check_cancelled()?;
            on_frame(frame)?;
            source.read()?;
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
    let emit_mode = if fitted.0 >= crop_w && fitted.1 >= crop_h {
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
    let mut ring = WanKvRing::new(req, &cfg.wan, storage_mode)?;
    let mut flash_rope_cache = FlashRopeCache::new();
    let mut rng = DeterministicNoiseRng::new(options.seed);
    let mut keyframes_generated = 0usize;

    let mut start_cond = make_keyframe_condition(
        req,
        cfg,
        &static_state,
        &source.frames[0],
        dtype,
        &mut ring,
        &mut flash_rope_cache,
        &mut rng,
    )
    .await?;
    keyframes_generated += 1;

    let total_windows = expected_frames.saturating_sub(1).div_ceil(options.window_size - 1).max(1);
    let mut window_idx = 0usize;
    while let Some(window) = source.next_window()? {
        req.check_cancelled()?;
        let end_cond = if window.needs_end_keyframe() {
            let cond = make_keyframe_condition(
                req,
                cfg,
                &static_state,
                &source.frames[window.end_idx],
                dtype,
                &mut ring,
                &mut flash_rope_cache,
                &mut rng,
            )
            .await?;
            keyframes_generated += 1;
            cond
        } else {
            start_cond.clone()
        };

        decode_window(
            req,
            cfg,
            &source.frames,
            window,
            &start_cond,
            &end_cond,
            dtype,
            emit_mode,
            fitted,
            canvas,
            &mut flash_rope_cache,
            &mut on_frame,
        )
        .await?;

        if window.is_full {
            let _ = req.maybe_yield(window_idx, total_windows.max(window_idx + 1))?;
        }
        start_cond = end_cond;
        window_idx += 1;
    }
    if let Some(cache) = &ring.in_ram {
        tracing::info!(in_ram = cache.stats()?.host_layers, on_card = ring.on_card.len(), of = cache.num_layers(), "the earlier key frames' layers");
    }

    Ok((keyframes_generated, Vec::new()))
}

/// End-to-end RGB8 streaming video super-resolution collecting all finished frames.
pub async fn upscale_rgb_frames(
    req: &mut Request<'_>,
    cfg: &RelayVsrConfig,
    frames: &[RgbImage],
    options: &UpscaleOptions,
    dtype: DType,
) -> AuthorResult<UpscaleResult> {
    let mut finished = Vec::with_capacity(frames.len());
    let mut rest = frames.iter().cloned();
    let (keyframes_generated, warnings) =
        upscale_rgb_frames_streaming(req, cfg, || Ok(rest.next()), frames.len(), options, dtype, |rgb| {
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
