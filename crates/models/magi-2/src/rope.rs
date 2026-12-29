//! Multimodal `FourierRope` (4-axis `(text_pos, t, h, w)` for Flagship 482B and 3-axis `(t, h, w)`
//! for Preview 114B / Refiner 7B) and shared video/audio/reference coordinate builders.
//!
//! Verified verbatim against:
//! - `SandAI-org/MAGI-2/inference/model/magi2.py` (`_freq_bands`, `FourierRope`, `apply_rope`)
//! - `SandAI-org/MAGI-2/inference/pipeline/data_proxy.py` (`_Clock`, `get_coords`, `to_4axis`, `_coords`)
//! - `SandAI-org/MAGI-2-preview/inference/model/magi2_preview.py` (`ElementWiseFourierEmbed`)

use strassen::prelude::*;

use crate::config::{DataProxyConfig, Magi2Error, Result};

/// Reference video frame rate used by upstream `inference/pipeline/references.py`.
pub const REFERENCE_VIDEO_FPS: f64 = 12.5;

/// Default RoPE inverse-frequency base temperature (`10000.0`).
pub const ROPE_THETA: f32 = 10_000.0;

/// Compute geometric inverse frequency bands verbatim from `magi2.py::_freq_bands`:
/// `exponent = arange(0, num_bands, int64).to(float32) / num_bands`, `bands = 1.0 / (10000.0 ** exponent)`.
pub fn freq_bands(num_bands: usize) -> Vec<f32> {
    if num_bands == 0 {
        return Vec::new();
    }
    let denom = num_bands as f32;
    (0..num_bands)
        .map(|i| {
            let exp = (i as f32) / denom;
            1.0_f32 / ROPE_THETA.powf(exp)
        })
        .collect()
}

/// Element-wise Fourier RoPE table builder matching `magi2.py::FourierRope` (4-axis multimodal)
/// and `magi2_preview.py::ElementWiseFourierEmbed` (3-axis).
///
/// - **Coordinate layout:**
///   - 3-axis (`multimodal = false`): `[L, 9]` = `(t, h, w, T, H, W, ref_T, ref_H, ref_W)`
///   - 4-axis (`multimodal = true`): `[L, 10]` = `(text_pos, t, h, w, T, H, W, ref_T, ref_H, ref_W)`
/// - **Centering & scaling:** `h` and `w` are centered on `(size - 1) / 2` (time `t` is NOT
///   centered), every spatial/temporal axis is rescaled by `(ref - 1) / (size - 1)` (or `1.0` when
///   both `ref == 1` and `size == 1`), and `text_pos` is used raw.
/// - **Band count:** `num_bands = rope_dim / 8`.
///   - Flagship 482B (`PreAdapter`: `rope_dim = hidden_size / num_heads_q = 6144 / 64 = 96`,
///     `multimodal = true`): `12` bands/axis × `4` axes = `48` sin + `48` cos = `96` rotated features.
///   - Full 128-dim 4-axis (`rope_dim = 128`, `multimodal = true`): `16` bands/axis × `4` axes = `64`
///     sin + `64` cos = `128` features.
///   - Preview 114B / Refiner 7B (`rope_dim = 128`, `multimodal = false`): `16` bands/axis × `3` axes
///     = `48` sin + `48` cos = `96` rotated features.
#[derive(Debug, Clone, PartialEq)]
pub struct FourierRope {
    rope_dim: usize,
    multimodal: bool,
    bands: Vec<f32>,
}

impl FourierRope {
    /// Construct a [`FourierRope`] from `rope_dim` (`num_bands = rope_dim / 8`) and `multimodal`.
    pub fn new(rope_dim: usize, multimodal: bool) -> Result<Self> {
        let num_bands = rope_dim / 8;
        if num_bands == 0 {
            return Err(Magi2Error::Config(format!(
                "FourierRope rope_dim ({rope_dim}) must be >= 8"
            )));
        }
        Ok(Self {
            rope_dim,
            multimodal,
            bands: freq_bands(num_bands),
        })
    }

    /// Construct directly with an explicit per-axis `num_bands` (e.g. `16` for 16 bands/axis = 128
    /// sin+cos on 4 axes, or `12` for Flagship's 96-dim rotation).
    pub fn with_num_bands(num_bands: usize, multimodal: bool) -> Result<Self> {
        if num_bands == 0 {
            return Err(Magi2Error::Config(
                "FourierRope num_bands must be > 0".into(),
            ));
        }
        Ok(Self {
            rope_dim: num_bands * 8,
            multimodal,
            bands: freq_bands(num_bands),
        })
    }

    #[inline]
    pub fn rope_dim(&self) -> usize {
        self.rope_dim
    }

    #[inline]
    pub fn is_multimodal(&self) -> bool {
        self.multimodal
    }

    #[inline]
    pub fn num_axes(&self) -> usize {
        if self.multimodal { 4 } else { 3 }
    }

    #[inline]
    pub fn num_bands(&self) -> usize {
        self.bands.len()
    }

    #[inline]
    pub fn bands(&self) -> &[f32] {
        &self.bands
    }

    /// Expected columns per coordinate row (`10` for 4-axis multimodal, `9` for 3-axis).
    #[inline]
    pub fn coord_stride(&self) -> usize {
        if self.multimodal { 10 } else { 9 }
    }

    /// Half-width of the emitted `[sin | cos]` feature vector (`num_axes * num_bands`).
    #[inline]
    pub fn half_dim(&self) -> usize {
        self.num_axes() * self.bands.len()
    }

    /// Total width of the emitted `[sin | cos]` feature vector (`2 * half_dim`).
    #[inline]
    pub fn feature_dim(&self) -> usize {
        2 * self.half_dim()
    }

    /// Compute flat `[L, feature_dim]` `[sin | cos]` RoPE features verbatim from `magi2.py::FourierRope`.
    pub fn forward(&self, coords: &[f32]) -> Result<Vec<f32>> {
        let stride = self.coord_stride();
        if !coords.len().is_multiple_of(stride) {
            return Err(Magi2Error::Shape(format!(
                "FourierRope coords len {} is not divisible by stride {stride}",
                coords.len()
            )));
        }
        let rows = coords.len() / stride;
        let half = self.half_dim();
        let feat = 2 * half;
        let mut out = vec![0.0_f32; rows * feat];
        let first = usize::from(self.multimodal);

        for r in 0..rows {
            let row = &coords[r * stride..(r + 1) * stride];
            let mut pos = [0.0_f32; 4];
            let mut axis_count = 0usize;
            if self.multimodal {
                pos[0] = row[0];
                axis_count = 1;
            }
            for k in 0..3 {
                let coord = row[first + k];
                let size = row[first + 3 + k];
                let reference = row[first + 6 + k];
                let scale = if reference == 1.0 && size == 1.0 {
                    1.0
                } else {
                    (reference - 1.0) / (size - 1.0)
                };
                if !scale.is_finite() {
                    return Err(Magi2Error::Shape(format!(
                        "FourierRope non-finite scale at row {r} axis {k}: size={size}, ref={reference}"
                    )));
                }
                let center = if k == 0 { 0.0 } else { (size - 1.0) * 0.5 };
                pos[axis_count + k] = (coord - center) * scale;
            }
            let total_axes = axis_count + 3;
            let dst = &mut out[r * feat..(r + 1) * feat];
            let (sin_dst, cos_dst) = dst.split_at_mut(half);
            let nb = self.bands.len();
            for ax in 0..total_axes {
                let p = pos[ax];
                for (b, &freq) in self.bands.iter().enumerate() {
                    let angle = p * freq;
                    let idx = ax * nb + b;
                    sin_dst[idx] = angle.sin();
                    cos_dst[idx] = angle.cos();
                }
            }
        }
        Ok(out)
    }

    /// Compute split `(cos, sin)` tables each of shape `[L, half_dim]` for direct use with
    /// Strassen's [`Ops::rope`].
    pub fn forward_cos_sin(&self, coords: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
        let combined = self.forward(coords)?;
        let half = self.half_dim();
        let rows = combined.len() / (2 * half);
        let mut cos = Vec::with_capacity(rows * half);
        let mut sin = Vec::with_capacity(rows * half);
        for row in combined.chunks_exact(2 * half) {
            sin.extend_from_slice(&row[..half]);
            cos.extend_from_slice(&row[half..]);
        }
        Ok((cos, sin))
    }

    /// Build Strassen [`HostTensor`] `(cos, sin)` pair of shape `[L, half_dim]` in `F32`.
    pub fn host_cos_sin_tensors(&self, coords: &[f32]) -> Result<(HostTensor, HostTensor)> {
        let (cos, sin) = self.forward_cos_sin(coords)?;
        let half = self.half_dim();
        let rows = cos.len() / half;
        let cos_t = HostTensor::from_f32(&cos, [rows, half])?;
        let sin_t = HostTensor::from_f32(&sin, [rows, half])?;
        Ok((cos_t, sin_t))
    }
}

/// Apply MAGI-2 partial rotary embedding verbatim from `magi2.py::apply_rope` on flat
/// `[rows, heads, head_dim]` F32 data using `[rows, 2 * half]` `[sin | cos]` features.
///
/// Channels `0..half` and `half..2*half` are rotated as:
/// - `out[i]        = x[i] * cos[i] - x[half + i] * sin[i]`
/// - `out[half + i] = x[half + i] * cos[i] + x[i] * sin[i]`
/// and tail channels `2*half..head_dim` are copied unchanged.
pub fn apply_rope_f32(
    x: &[f32],
    rope: &[f32],
    rows: usize,
    heads: usize,
    head_dim: usize,
) -> Result<Vec<f32>> {
    if x.len() != rows * heads * head_dim {
        return Err(Magi2Error::Shape(format!(
            "apply_rope_f32 input len {} != {rows}*{heads}*{head_dim}",
            x.len()
        )));
    }
    if rows == 0 {
        return Ok(Vec::new());
    }
    if !rope.len().is_multiple_of(rows) {
        return Err(Magi2Error::Shape(format!(
            "apply_rope_f32 rope len {} not divisible by rows {rows}",
            rope.len()
        )));
    }
    let rope_dim = rope.len() / rows;
    if !rope_dim.is_multiple_of(2) || rope_dim > head_dim {
        return Err(Magi2Error::Shape(format!(
            "apply_rope_f32 invalid rope_dim {rope_dim} for head_dim {head_dim}"
        )));
    }
    let half = rope_dim / 2;
    let mut out = vec![0.0_f32; x.len()];
    for r in 0..rows {
        let sin = &rope[r * rope_dim..r * rope_dim + half];
        let cos = &rope[r * rope_dim + half..(r + 1) * rope_dim];
        for h in 0..heads {
            let base = (r * heads + h) * head_dim;
            for i in 0..half {
                let x1 = x[base + i];
                let x2 = x[base + half + i];
                let s = sin[i];
                let c = cos[i];
                out[base + i] = x1 * c - x2 * s;
                out[base + half + i] = x2 * c + x1 * s;
            }
            out[base + rope_dim..base + head_dim]
                .copy_from_slice(&x[base + rope_dim..base + head_dim]);
        }
    }
    Ok(out)
}

/// Apply MAGI-2 partial rotary embedding inside a Strassen [`Ops<'g>`] graph.
///
/// `x` has shape `[1, rows, heads, head_dim]`; `cos` and `sin` each have shape `[rows, half]`.
pub fn apply_rope_ops<'g>(
    ops: &Ops<'g>,
    x: Value<'g>,
    cos: Value<'g>,
    sin: Value<'g>,
) -> strassen::prelude::Result<Value<'g>> {
    ops.rope(x, cos, sin, false, ROPE_THETA)
}

/// Shared video/audio time clock verbatim from `data_proxy.py::_Clock`.
#[derive(Debug, Clone)]
pub struct MagiClock {
    pub cfg: DataProxyConfig,
    pub temporal_stride: usize,
}

impl MagiClock {
    pub fn new(cfg: DataProxyConfig, temporal_stride: usize) -> Self {
        Self {
            cfg,
            temporal_stride,
        }
    }

    /// Span in seconds of `latent_t` video latents (`(1 + (latent_t - 1) * stride) / fps`).
    pub fn video_seconds(&self, latent_t: usize, fps: f64) -> f64 {
        if latent_t == 0 {
            return 0.0;
        }
        (1.0 + ((latent_t - 1) * self.temporal_stride) as f64) / fps
    }

    /// Span in seconds of `n` audio latent rows (`n / audio_latent_fps`).
    pub fn audio_seconds(&self, n: usize) -> f64 {
        if n == 0 {
            return 0.0;
        }
        (n as f64) / self.cfg.audio_latent_fps
    }

    /// Shared time-axis positions of `latent_t` video latents (`time_pos_fps` units/second).
    /// First latent sits at `0.0`; subsequent latents sit at the centers of equal shares of the rest.
    pub fn video_positions(&self, latent_t: usize, fps: f64, seconds: Option<f64>) -> Vec<f32> {
        if latent_t == 0 {
            return Vec::new();
        }
        if latent_t == 1 {
            return vec![0.0];
        }
        let secs = seconds.unwrap_or_else(|| self.video_seconds(latent_t, fps));
        let first_frame_sec = 1.0 / fps;
        let chunk = (secs - first_frame_sec) / ((latent_t - 1) as f64);
        let mut out = Vec::with_capacity(latent_t);
        out.push(0.0);
        for i in 0..(latent_t - 1) {
            let t = (first_frame_sec + chunk * (i as f64 + 0.5)) * self.cfg.time_pos_fps;
            out.push(t as f32);
        }
        out
    }

    /// Shared time-axis positions of `n` audio latent rows starting at `start` (in time-axis units).
    pub fn audio_positions(&self, n: usize, start: f64, seconds: Option<f64>) -> Vec<f32> {
        if n == 0 {
            return Vec::new();
        }
        let step = match seconds {
            Some(s) => s / (n as f64),
            None => 1.0 / self.cfg.audio_latent_fps,
        };
        (0..n)
            .map(|i| (start + (i as f64 + 0.5) * step * self.cfg.time_pos_fps) as f32)
            .collect()
    }
}

/// Build `[T * H * W, 9]` 3-axis grid coordinates `(t, h, w, T, H, W, ref_T, ref_H, ref_W)`.
pub fn build_grid_coords_3axis(
    shape: [usize; 3],
    ref_shape: [usize; 3],
    time_positions: Option<&[f32]>,
) -> Result<Vec<f32>> {
    let [t_len, h_len, w_len] = shape;
    if let Some(tp) = time_positions {
        if tp.len() != t_len {
            return Err(Magi2Error::Shape(format!(
                "time_positions len {} != grid T {t_len}",
                tp.len()
            )));
        }
    }
    let meta = [
        t_len as f32,
        h_len as f32,
        w_len as f32,
        ref_shape[0] as f32,
        ref_shape[1] as f32,
        ref_shape[2] as f32,
    ];
    let mut out = Vec::with_capacity(t_len * h_len * w_len * 9);
    for ti in 0..t_len {
        let t_val = time_positions.map_or(ti as f32, |tp| tp[ti]);
        for hi in 0..h_len {
            for wi in 0..w_len {
                out.push(t_val);
                out.push(hi as f32);
                out.push(wi as f32);
                out.extend_from_slice(&meta);
            }
        }
    }
    Ok(out)
}

/// Prepend `text_pos` to `[L, 9]` coordinates to form `[L, 10]` 4-axis multimodal coordinates.
/// When `zero_thw` is `true`, `(t, h, w)` are zeroed (used for TEXT and padding rows).
pub fn to_4axis(coords_9: &[f32], text_pos: &[f32], zero_thw: bool) -> Result<Vec<f32>> {
    if !coords_9.len().is_multiple_of(9) {
        return Err(Magi2Error::Shape(format!(
            "to_4axis expected multiple of 9 floats, got {}",
            coords_9.len()
        )));
    }
    let rows = coords_9.len() / 9;
    if text_pos.len() != rows {
        return Err(Magi2Error::Shape(format!(
            "to_4axis text_pos len {} != rows {rows}",
            text_pos.len()
        )));
    }
    let mut out = Vec::with_capacity(rows * 10);
    for r in 0..rows {
        let src = &coords_9[r * 9..(r + 1) * 9];
        out.push(text_pos[r]);
        if zero_thw {
            out.extend_from_slice(&[0.0, 0.0, 0.0]);
        } else {
            out.extend_from_slice(&src[0..3]);
        }
        out.extend_from_slice(&src[3..9]);
    }
    Ok(out)
}

/// Reference slot geometry summary for coordinate construction (`data_proxy.py::_coords`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReferenceCoordSpecs {
    /// Length in audio latent frames for each reference audio slot.
    pub audio_lens: Vec<usize>,
    /// Index of the parent reference video for each reference audio, or `-1` if standalone.
    pub audio_parents: Vec<isize>,
    /// Spatial `[H, W]` latent dimensions for each reference image.
    pub image_hw: Vec<[usize; 2]>,
    /// Spatiotemporal `[T, H, W]` latent dimensions for each reference video.
    pub video_thw: Vec<[usize; 3]>,
}

/// Build the complete `[total_rows, 10]` 4-axis multimodal coordinate tensor verbatim from
/// `data_proxy.py::_coords` + `Sequence.__init__`:
/// `[video | audio | text | ref_audios | ref_images | ref_videos | pad]`.
#[allow(clippy::too_many_arguments)]
pub fn build_multimodal_coords(
    cfg: &DataProxyConfig,
    grid: [usize; 3],
    fps: f64,
    temporal_stride: usize,
    audio_len: usize,
    text_len: usize,
    refs: &ReferenceCoordSpecs,
    pad_rows: usize,
) -> Result<Vec<f32>> {
    if refs.audio_lens.len() != refs.audio_parents.len() {
        return Err(Magi2Error::Shape(format!(
            "refs audio_lens ({}) != audio_parents ({})",
            refs.audio_lens.len(),
            refs.audio_parents.len()
        )));
    }
    let clock = MagiClock::new(cfg.clone(), temporal_stride);
    let tpf = cfg.time_pos_fps;
    let seconds = clock
        .video_seconds(grid[0], fps)
        .max(clock.audio_seconds(audio_len));

    let mut all = Vec::new();
    let mut cursor = 0usize;

    // 1. Video
    let v_pos = clock.video_positions(grid[0], fps, Some(seconds));
    let v_c9 = build_grid_coords_3axis(grid, grid, Some(&v_pos))?;
    let v_rows = grid[0] * grid[1] * grid[2];
    all.extend(to_4axis(&v_c9, &vec![cursor as f32; v_rows], false)?);
    cursor += 1;

    // 2. Audio
    if audio_len > 0 {
        let a_pos = clock.audio_positions(audio_len, 0.0, Some(seconds));
        let a_c9 = build_grid_coords_3axis([audio_len, 1, 1], [audio_len, 1, 1], Some(&a_pos))?;
        all.extend(to_4axis(&a_c9, &vec![cursor as f32; audio_len], false)?);
        cursor += 1;
    }

    // 3. Text
    if text_len > 0 {
        let t_c9 = build_grid_coords_3axis([text_len, 1, 1], [1, 1, 1], None)?;
        let text_axis: Vec<f32> = (cursor..cursor + text_len).map(|i| i as f32).collect();
        all.extend(to_4axis(&t_c9, &text_axis, true)?);
        cursor += text_len + 1;
    }

    // 4. Reference slots (standalone audios, images, videos + paired tracks)
    let mut paired_video_to_audio = std::collections::BTreeMap::<usize, usize>::new();
    for (k, &parent) in refs.audio_parents.iter().enumerate() {
        if parent >= 0 {
            paired_video_to_audio.insert(parent as usize, k);
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
    enum SlotKey {
        Audio(usize),
        Image(usize),
        Video(usize),
    }

    let mut slots: Vec<(SlotKey, f64)> = Vec::new();
    for (k, (&alen, &parent)) in refs.audio_lens.iter().zip(&refs.audio_parents).enumerate() {
        if parent == -1 {
            slots.push((SlotKey::Audio(k), clock.audio_seconds(alen)));
        }
    }
    for k in 0..refs.image_hw.len() {
        slots.push((SlotKey::Image(k), 0.0));
    }
    for (k, &thw) in refs.video_thw.iter().enumerate() {
        let mut span = clock.video_seconds(thw[0], REFERENCE_VIDEO_FPS);
        if let Some(&ak) = paired_video_to_audio.get(&k) {
            span = span.max(clock.audio_seconds(refs.audio_lens[ak]));
        }
        slots.push((SlotKey::Video(k), span));
    }

    let mut where_map = std::collections::BTreeMap::<SlotKey, (usize, f64)>::new();
    let mut start = (seconds + 1.0) * tpf;
    for (key, span) in slots {
        where_map.insert(key, (cursor, start));
        cursor += 1;
        start += (span + 1.0) * tpf;
    }

    for (k, (&alen, &parent)) in refs.audio_lens.iter().zip(&refs.audio_parents).enumerate() {
        let key = if parent == -1 {
            SlotKey::Audio(k)
        } else {
            SlotKey::Video(parent as usize)
        };
        let &(group, t0) = where_map.get(&key).ok_or_else(|| {
            Magi2Error::Shape(format!("reference audio {k} references invalid parent {parent}"))
        })?;
        let a_pos = clock.audio_positions(alen, t0, None);
        let a_c9 = build_grid_coords_3axis([alen, 1, 1], [alen, 1, 1], Some(&a_pos))?;
        all.extend(to_4axis(&a_c9, &vec![group as f32; alen], false)?);
    }

    for (k, &[h, w]) in refs.image_hw.iter().enumerate() {
        let (group, t0) = where_map[&SlotKey::Image(k)];
        let i_c9 = build_grid_coords_3axis([1, h, w], [1, h, w], Some(&[t0 as f32]))?;
        all.extend(to_4axis(&i_c9, &vec![group as f32; h * w], false)?);
    }

    for (k, &thw) in refs.video_thw.iter().enumerate() {
        let (group, t0) = where_map[&SlotKey::Video(k)];
        let v_pos: Vec<f32> = clock
            .video_positions(thw[0], REFERENCE_VIDEO_FPS, None)
            .into_iter()
            .map(|p| t0 as f32 + p)
            .collect();
        let v_c9 = build_grid_coords_3axis(thw, thw, Some(&v_pos))?;
        let n = thw[0] * thw[1] * thw[2];
        all.extend(to_4axis(&v_c9, &vec![group as f32; n], false)?);
    }

    // 5. Padding rows
    if pad_rows > 0 {
        let p_c9 = build_grid_coords_3axis([pad_rows, 1, 1], [pad_rows, 1, 1], None)?;
        all.extend(to_4axis(&p_c9, &vec![0.0; pad_rows], true)?);
    }

    Ok(all)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn freq_bands_and_multimodal_rope_dimensions() {
        // 16 bands/axis * 4 axes = 64 sin + 64 cos = 128 features.
        let rope_128 = FourierRope::new(128, true).unwrap();
        assert_eq!(rope_128.num_bands(), 16);
        assert_eq!(rope_128.half_dim(), 64);
        assert_eq!(rope_128.feature_dim(), 128);
        assert!((rope_128.bands()[0] - 1.0).abs() < 1e-7);
        assert!((rope_128.bands()[8] - 1e-2).abs() < 1e-6);
        for pair in rope_128.bands().windows(2) {
            assert!(pair[0] > pair[1], "bands must strictly decrease");
        }

        // Flagship 482B verbatim: hidden_size / num_heads_q = 6144 / 64 = 96 -> 12 bands/axis -> 96 features.
        let rope_flagship = FourierRope::new(96, true).unwrap();
        assert_eq!(rope_flagship.num_bands(), 12);
        assert_eq!(rope_flagship.half_dim(), 48);
        assert_eq!(rope_flagship.feature_dim(), 96);
    }

    #[test]
    fn fourier_rope_centering_scaling_and_orthogonal_rotation() {
        let rope = FourierRope::new(128, true).unwrap();
        // Two rows:
        // Row 0: text_pos=3, (t=0, h=1, w=1) on grid (1, 3, 3) with ref (1, 3, 3) -> centered h=0, w=0, scale=1
        // Row 1: text_pos=0, (t=2, h=0, w=2) on grid (3, 3, 3) with ref (5, 5, 5) -> scales=(2,2,2), pos=(0, 4, -2, +2)
        let coords = vec![
            3.0, 0.0, 1.0, 1.0, 1.0, 3.0, 3.0, 1.0, 3.0, 3.0, // row 0
            0.0, 2.0, 0.0, 2.0, 3.0, 3.0, 3.0, 5.0, 5.0, 5.0, // row 1
        ];
        let feats = rope.forward(&coords).unwrap();
        assert_eq!(feats.len(), 2 * 128);

        // Row 0: t=0, centered h=0, centered w=0 => axes 1..3 have sin=0, cos=1; axis 0 has pos=3.0.
        let r0_sin = &feats[0..64];
        let r0_cos = &feats[64..128];
        for b in 0..16 {
            let expected_ang = 3.0_f32 * rope.bands()[b];
            assert!((r0_sin[b] - expected_ang.sin()).abs() < 1e-6);
            assert!((r0_cos[b] - expected_ang.cos()).abs() < 1e-6);
            for ax in 1..4 {
                assert!(r0_sin[ax * 16 + b].abs() < 1e-6);
                assert!((r0_cos[ax * 16 + b] - 1.0).abs() < 1e-6);
            }
        }

        // Row 1: text=0, t=2*2=4, h=(0-1)*2=-2, w=(2-1)*2=+2.
        let r1_sin = &feats[128..192];
        assert!((r1_sin[16] - 4.0_f32.sin()).abs() < 1e-6);
        assert!((r1_sin[32] - (-2.0_f32).sin()).abs() < 1e-6);
        assert!((r1_sin[48] - 2.0_f32.sin()).abs() < 1e-6);

        // Rotation preserves L2 norm and leaves unrotated tail channels untouched (96 rotated of 128).
        let rope96 = FourierRope::new(96, true).unwrap();
        let f96 = rope96.forward(&coords).unwrap();
        let x: Vec<f32> = (0..(2 * 2 * 128)).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();
        let y = apply_rope_f32(&x, &f96, 2, 2, 128).unwrap();
        for r in 0..2 {
            for h in 0..2 {
                let base = (r * 2 + h) * 128;
                let nx: f32 = x[base..base + 96].iter().map(|v| v * v).sum();
                let ny: f32 = y[base..base + 96].iter().map(|v| v * v).sum();
                assert!((nx - ny).abs() < 1e-4, "RoPE must be norm-preserving");
                assert_eq!(&x[base + 96..base + 128], &y[base + 96..base + 128]);
            }
        }
    }

    #[test]
    fn clock_and_multimodal_coords_match_upstream_layout() {
        let cfg = DataProxyConfig::flagship_482b();
        let clock = MagiClock::new(cfg.clone(), 4);
        // 5s @ 12.5 fps -> 17 video latents, video_seconds = (1 + 16*4)/12.5 = 5.2s
        assert!((clock.video_seconds(17, 12.5) - 5.2).abs() < 1e-9);
        let vp = clock.video_positions(17, 12.5, None);
        assert_eq!(vp.len(), 17);
        assert_eq!(vp[0], 0.0);
        // Next frame at (1/12.5 + 0.5 * (5.2 - 1/12.5)/16) * 5.0 = (0.08 + 0.16) * 5.0 = 1.2
        assert!((vp[1] - 1.2).abs() < 1e-5);

        let coords = build_multimodal_coords(
            &cfg,
            [2, 2, 2],
            12.5,
            4,
            3,
            4,
            &ReferenceCoordSpecs::default(),
            1,
        )
        .unwrap();
        // 8 video + 3 audio + 4 text + 1 pad = 16 rows * 10 floats
        assert_eq!(coords.len(), 16 * 10);
        // Text rows sit at text_pos 2,3,4,5 with zero (t,h,w)
        let text_row0 = &coords[(8 + 3) * 10..(8 + 3 + 1) * 10];
        assert_eq!(text_row0[0], 2.0);
        assert_eq!(&text_row0[1..4], &[0.0, 0.0, 0.0]);
    }
}
