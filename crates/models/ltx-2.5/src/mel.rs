//! Pure-Rust exact-parity LTX-2.5 audio mel spectrogram frontend (`mel.rs`).
//!
//! Matches `packages/ltx-2.5/ltx_2_5/mel.py` and upstream `ltx_core/model/audio_vae/ops.py`
//! (`AudioProcessor`) without Python or `torchaudio`:
//! - Polyphase windowed-sinc resampling (`sinc_interp_hann` default matching `torchaudio.functional.resample`,
//!   plus `sinc_interp_kaiser` and BigVGAN `kaiser_sinc_filter1d`).
//! - Mono-to-stereo broadcast (or channel truncation) to `config.channels` (2 for LTX-2.5).
//! - Center reflect-padded STFT with periodic Hann window (`n_fft = 1024`, `win_length = 1024`,
//!   `hop_length = 160`, `power = 1.0` magnitude).
//! - 64-bin Slaney-scale, Slaney-area-normalized mel filterbank (`f_min = 0.0`, `f_max = 8000.0`).
//! - Clamped natural log `ln(max(mel, 1e-5))` arranged as `[1, channels, frames, n_mels]` (`DType::F32`).

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};
use strassen::v1::ctx::StepCtx;
use strassen::v1::tensor::Tensor;

use crate::{LTX25_AUDIO_HOP_LENGTH, LTX25_AUDIO_SAMPLE_RATE, Ltx25Error, Result};

pub const LTX25_MEL_DEFAULT_SAMPLE_RATE: u32 = LTX25_AUDIO_SAMPLE_RATE;
pub const LTX25_MEL_DEFAULT_N_FFT: usize = 1024;
pub const LTX25_MEL_DEFAULT_WIN_LENGTH: usize = 1024;
pub const LTX25_MEL_DEFAULT_HOP_LENGTH: usize = LTX25_AUDIO_HOP_LENGTH as usize;
pub const LTX25_MEL_DEFAULT_N_MELS: usize = 64;
pub const LTX25_MEL_DEFAULT_CHANNELS: usize = 2;
pub const LTX25_MEL_LOG_CLAMP_MIN: f32 = 1e-5;
pub const LTX25_RESAMPLE_DEFAULT_LOWPASS_FILTER_WIDTH: usize = 6;
pub const LTX25_RESAMPLE_DEFAULT_ROLLOFF: f64 = 0.99;
pub const LTX25_RESAMPLE_KAISER_DEFAULT_BETA: f64 = 14.769_656_459_379_492;

/// Window function used by polyphase sinc resampling (`torchaudio.functional.resample`).
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResampleWindow {
    /// `torchaudio.functional.resample` default (`resampling_method="sinc_interp_hann"`).
    #[default]
    Hann,
    /// `torchaudio.functional.resample(..., resampling_method="sinc_interp_kaiser", beta=...)`.
    Kaiser { beta: f64 },
}

/// Padding mode for centered STFT (`torch.stft(..., center=True, pad_mode=...)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StftPadMode {
    #[default]
    Reflect,
    Zero,
    Replicate,
}

/// Complete configuration for the LTX-2.5 log-mel spectrogram frontend.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Ltx25MelConfig {
    pub sample_rate: u32,
    pub n_fft: usize,
    pub win_length: usize,
    pub hop_length: usize,
    pub n_mels: usize,
    pub channels: usize,
    pub f_min: f64,
    pub f_max: f64,
    pub power: f32,
    pub center: bool,
    pub pad_mode: StftPadMode,
    pub log_clamp_min: f32,
    pub resample_window: ResampleWindow,
    pub resample_lowpass_filter_width: usize,
    pub resample_rolloff: f64,
}

impl Default for Ltx25MelConfig {
    fn default() -> Self {
        Self::ltx25()
    }
}

impl Ltx25MelConfig {
    /// Canonical LTX-2.5 Audio VAE mel frontend configuration:
    /// 16 kHz stereo, `n_fft = 1024`, `win_length = 1024`, `hop_length = 160`, 64 Slaney mel bins,
    /// magnitude STFT (`power = 1.0`), centered reflect padding, `ln(max(x, 1e-5))`.
    pub fn ltx25() -> Self {
        Self {
            sample_rate: LTX25_MEL_DEFAULT_SAMPLE_RATE,
            n_fft: LTX25_MEL_DEFAULT_N_FFT,
            win_length: LTX25_MEL_DEFAULT_WIN_LENGTH,
            hop_length: LTX25_MEL_DEFAULT_HOP_LENGTH,
            n_mels: LTX25_MEL_DEFAULT_N_MELS,
            channels: LTX25_MEL_DEFAULT_CHANNELS,
            f_min: 0.0,
            f_max: f64::from(LTX25_MEL_DEFAULT_SAMPLE_RATE) / 2.0,
            power: 1.0,
            center: true,
            pad_mode: StftPadMode::Reflect,
            log_clamp_min: LTX25_MEL_LOG_CLAMP_MIN,
            resample_window: ResampleWindow::Hann,
            resample_lowpass_filter_width: LTX25_RESAMPLE_DEFAULT_LOWPASS_FILTER_WIDTH,
            resample_rolloff: LTX25_RESAMPLE_DEFAULT_ROLLOFF,
        }
    }

    /// Validate all mel frontend hyperparameters loudly.
    pub fn validate(&self) -> Result<()> {
        if self.sample_rate == 0 {
            return Err(Ltx25Error::Config(
                "mel sample_rate must be > 0".into(),
            ));
        }
        if self.n_fft < 2 {
            return Err(Ltx25Error::Config(format!(
                "mel n_fft ({}) must be >= 2",
                self.n_fft
            )));
        }
        if self.win_length == 0 || self.win_length > self.n_fft {
            return Err(Ltx25Error::Config(format!(
                "mel win_length ({}) must be in 1..=n_fft ({})",
                self.win_length, self.n_fft
            )));
        }
        if self.hop_length == 0 {
            return Err(Ltx25Error::Config(
                "mel hop_length must be > 0".into(),
            ));
        }
        if self.n_mels == 0 {
            return Err(Ltx25Error::Config(
                "mel n_mels must be > 0".into(),
            ));
        }
        if self.channels == 0 {
            return Err(Ltx25Error::Config(
                "mel channels must be > 0".into(),
            ));
        }
        let nyquist = f64::from(self.sample_rate) / 2.0;
        if !self.f_min.is_finite()
            || !self.f_max.is_finite()
            || self.f_min < 0.0
            || self.f_max <= self.f_min
            || self.f_max > nyquist + 1e-6
        {
            return Err(Ltx25Error::Config(format!(
                "mel frequency bounds [f_min={}, f_max={}] must satisfy 0 <= f_min < f_max <= nyquist ({nyquist})",
                self.f_min, self.f_max
            )));
        }
        if !self.power.is_finite() || self.power <= 0.0 {
            return Err(Ltx25Error::Config(format!(
                "mel power ({}) must be finite and > 0",
                self.power
            )));
        }
        if !self.log_clamp_min.is_finite() || self.log_clamp_min <= 0.0 {
            return Err(Ltx25Error::Config(format!(
                "mel log_clamp_min ({}) must be finite and > 0",
                self.log_clamp_min
            )));
        }
        if self.resample_lowpass_filter_width == 0 {
            return Err(Ltx25Error::Config(
                "resample_lowpass_filter_width must be > 0".into(),
            ));
        }
        if !self.resample_rolloff.is_finite()
            || self.resample_rolloff <= 0.0
            || self.resample_rolloff > 1.0
        {
            return Err(Ltx25Error::Config(format!(
                "resample_rolloff ({}) must be in (0, 1]",
                self.resample_rolloff
            )));
        }
        if let ResampleWindow::Kaiser { beta } = self.resample_window
            && (!beta.is_finite() || beta < 0.0)
        {
            return Err(Ltx25Error::Config(format!(
                "kaiser beta ({beta}) must be finite and >= 0"
            )));
        }
        Ok(())
    }
}

// ============================================================================
// Special Functions & Windowed Sinc Filters
// ============================================================================

/// Zero-order modified Bessel function of the first kind `I_0(x)` evaluated in `f64`
/// via convergent Taylor series to full double precision (~1e-15 relative accuracy across
/// the Kaiser window domain).
pub fn bessel_i0(x: f64) -> f64 {
    let half = 0.5 * x.abs();
    let half_sq = half * half;
    let mut term = 1.0f64;
    let mut sum = 1.0f64;
    for k in 1..=64 {
        let kf = k as f64;
        term *= half_sq / (kf * kf);
        sum += term;
        if term <= sum * 1e-16 {
            break;
        }
    }
    sum
}

#[inline]
fn sinc_f64(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        let px = PI * x;
        px.sin() / px
    }
}

/// Kaiser-windowed sinc low-pass filter matching Diffusers `vocoder.py::kaiser_sinc_filter1d`.
pub fn kaiser_sinc_filter1d(cutoff: f64, half_width: f64, kernel_size: usize) -> Result<Vec<f32>> {
    if kernel_size == 0 {
        return Err(Ltx25Error::Config(
            "kaiser_sinc_filter1d kernel_size must be > 0".into(),
        ));
    }
    if !cutoff.is_finite() || !(0.0..=0.5).contains(&cutoff) {
        return Err(Ltx25Error::Config(format!(
            "kaiser_sinc_filter1d cutoff ({cutoff}) must be in [0.0, 0.5]"
        )));
    }
    if !half_width.is_finite() || half_width < 0.0 {
        return Err(Ltx25Error::Config(format!(
            "kaiser_sinc_filter1d half_width ({half_width}) must be finite and >= 0"
        )));
    }

    let delta_f = 4.0 * half_width;
    let half_size = (kernel_size / 2) as f64;
    let amplitude = 2.285 * (half_size - 1.0) * PI * delta_f + 7.95;
    let beta = if amplitude > 50.0 {
        0.1102 * (amplitude - 8.7)
    } else if amplitude >= 21.0 {
        0.5842 * (amplitude - 21.0).powf(0.4) + 0.07886 * (amplitude - 21.0)
    } else {
        0.0
    };

    if cutoff == 0.0 {
        return Ok(vec![0.0f32; kernel_size]);
    }

    let i0_beta = bessel_i0(beta);
    let even = kernel_size.is_multiple_of(2);
    let mut filter = Vec::with_capacity(kernel_size);
    let mut sum = 0.0f64;

    for n in 0..kernel_size {
        // Symmetric Kaiser window (periodic = False) matching `torch.kaiser_window(K, beta=beta, periodic=False)`.
        let win = if kernel_size == 1 {
            1.0
        } else {
            let ratio = 2.0 * (n as f64) / ((kernel_size - 1) as f64) - 1.0;
            let arg = (1.0 - ratio * ratio).max(0.0).sqrt();
            bessel_i0(beta * arg) / i0_beta
        };
        let t_raw = if even {
            (n as f64) - half_size + 0.5
        } else {
            (n as f64) - half_size
        };
        let t = 2.0 * cutoff * t_raw;
        let v = 2.0 * cutoff * win * sinc_f64(t);
        sum += v;
        filter.push(v);
    }

    let inv_sum = if sum != 0.0 { 1.0 / sum } else { 0.0 };
    Ok(filter.into_iter().map(|v| (v * inv_sum) as f32).collect())
}

/// Periodic Hann window matching `torch.hann_window(win_length, periodic=True)`.
pub fn hann_window_periodic(win_length: usize) -> Vec<f64> {
    if win_length == 0 {
        return Vec::new();
    }
    if win_length == 1 {
        return vec![1.0];
    }
    let denom = win_length as f64;
    (0..win_length)
        .map(|n| 0.5 * (1.0 - (2.0 * PI * (n as f64) / denom).cos()))
        .collect()
}

// ============================================================================
// Polyphase Windowed-Sinc Resampling (`torchaudio.functional.resample`)
// ============================================================================

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Polyphase windowed-sinc resampling matching `torchaudio.functional.resample` over channel-major
/// `[channels, samples]` `f32` audio. Returns `(resampled_interleaved_by_channel, new_samples)`.
pub fn resample_waveform(
    waveform: &[f32],
    channels: usize,
    orig_freq: u32,
    new_freq: u32,
    window: ResampleWindow,
) -> Result<(Vec<f32>, usize)> {
    resample_waveform_with_params(
        waveform,
        channels,
        orig_freq,
        new_freq,
        window,
        LTX25_RESAMPLE_DEFAULT_LOWPASS_FILTER_WIDTH,
        LTX25_RESAMPLE_DEFAULT_ROLLOFF,
    )
}

fn build_sinc_resample_kernels(
    orig_r: usize,
    new_r: usize,
    window: ResampleWindow,
    lowpass_filter_width: usize,
    rolloff: f64,
) -> Result<(Vec<f64>, usize, usize)> {
    let base_freq = (orig_r.min(new_r) as f64) * rolloff;
    let width = ((lowpass_filter_width as f64) * (orig_r as f64) / base_freq).ceil() as usize;
    let kernel_len = 2usize
        .checked_mul(width)
        .and_then(|v| v.checked_add(orig_r))
        .ok_or_else(|| Ltx25Error::Config("resample kernel length overflow".into()))?;
    let table_len = new_r
        .checked_mul(kernel_len)
        .ok_or_else(|| Ltx25Error::Config("resample kernel table overflow".into()))?;

    let lfw = lowpass_filter_width as f64;
    let scale = base_freq / (orig_r as f64);
    let i0_beta = match window {
        ResampleWindow::Hann => 1.0,
        ResampleWindow::Kaiser { beta } => bessel_i0(beta),
    };

    // Build polyphase kernel table [new_r, kernel_len].
    // Out-of-window taps (`|t| >= lfw`) are forced strictly to `0.0` (exact `torchaudio` parity
    // for both Hann and Kaiser windows, including `beta == 0.0`).
    let mut kernels = vec![0.0f64; table_len];
    for p in 0..new_r {
        let phase_shift = -(p as f64) / (new_r as f64);
        let row = &mut kernels[p * kernel_len..(p + 1) * kernel_len];
        for (j, slot) in row.iter_mut().enumerate() {
            let idx_val = (j as isize - width as isize) as f64 / (orig_r as f64);
            let t = (phase_shift + idx_val) * base_freq;
            if t.abs() >= lfw {
                *slot = 0.0;
                continue;
            }
            let w = match window {
                ResampleWindow::Hann => {
                    let c = (t * PI / lfw / 2.0).cos();
                    c * c
                }
                ResampleWindow::Kaiser { beta } => {
                    let ratio = t / lfw;
                    let arg = (1.0 - ratio * ratio).max(0.0).sqrt();
                    bessel_i0(beta * arg) / i0_beta
                }
            };
            *slot = sinc_f64(t) * w * scale;
        }
    }

    Ok((kernels, width, kernel_len))
}

/// Polyphase windowed-sinc resampling with explicit `lowpass_filter_width` and `rolloff`.
pub fn resample_waveform_with_params(
    waveform: &[f32],
    channels: usize,
    orig_freq: u32,
    new_freq: u32,
    window: ResampleWindow,
    lowpass_filter_width: usize,
    rolloff: f64,
) -> Result<(Vec<f32>, usize)> {
    if channels == 0 {
        return Err(Ltx25Error::Config(
            "resample_waveform channels must be > 0".into(),
        ));
    }
    if orig_freq == 0 || new_freq == 0 {
        return Err(Ltx25Error::Config(format!(
            "resample_waveform frequencies must be > 0 (got orig={orig_freq}, new={new_freq})"
        )));
    }
    if !waveform.len().is_multiple_of(channels) {
        return Err(Ltx25Error::Config(format!(
            "resample_waveform length ({}) is not divisible by channels ({channels})",
            waveform.len()
        )));
    }
    if lowpass_filter_width == 0 || !rolloff.is_finite() || rolloff <= 0.0 || rolloff > 1.0 {
        return Err(Ltx25Error::Config(format!(
            "resample_waveform invalid lowpass_filter_width={lowpass_filter_width} rolloff={rolloff}"
        )));
    }
    if let ResampleWindow::Kaiser { beta } = window
        && (!beta.is_finite() || beta < 0.0)
    {
        return Err(Ltx25Error::Config(format!(
            "resample_waveform invalid Kaiser beta={beta}"
        )));
    }

    let orig_len = waveform.len() / channels;
    if orig_len == 0 {
        return Ok((Vec::new(), 0));
    }
    if orig_freq == new_freq {
        return Ok((waveform.to_vec(), orig_len));
    }

    let g = gcd_u64(u64::from(orig_freq), u64::from(new_freq));
    let orig_r = (u64::from(orig_freq) / g) as usize;
    let new_r = (u64::from(new_freq) / g) as usize;

    let (kernels, width, kernel_len) =
        build_sinc_resample_kernels(orig_r, new_r, window, lowpass_filter_width, rolloff)?;

    let target_len = (new_r as u128 * orig_len as u128).div_ceil(orig_r as u128) as usize;
    let total_out = channels
        .checked_mul(target_len)
        .ok_or_else(|| Ltx25Error::Config("resampled waveform length overflow".into()))?;
    let mut out = vec![0.0f32; total_out];

    for c in 0..channels {
        let src = &waveform[c * orig_len..(c + 1) * orig_len];
        let dst = &mut out[c * target_len..(c + 1) * target_len];
        for (k, slot) in dst.iter_mut().enumerate() {
            let m = k / new_r;
            let p = k % new_r;
            let krow = &kernels[p * kernel_len..(p + 1) * kernel_len];
            let base = m * orig_r;
            let j_start = width.saturating_sub(base);
            let j_end = kernel_len.min((width + orig_len).saturating_sub(base));
            let mut acc = 0.0f64;
            for (j, &kval) in krow.iter().enumerate().take(j_end).skip(j_start) {
                let src_idx = base + j - width;
                acc += f64::from(src[src_idx]) * kval;
            }
            *slot = acc as f32;
        }
    }

    Ok((out, target_len))
}

// ============================================================================
// STFT Magnitude & Slaney Mel Filterbank
// ============================================================================

/// In-place radix-2 Cooley-Tukey complex FFT (power-of-two `n`).
fn fft_radix2_in_place(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    debug_assert!(n.is_power_of_two() && im.len() == n);

    // Bit-reversal permutation.
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let angle_step = -2.0 * PI / (len as f64);
        let mut start = 0usize;
        while start < n {
            for k in 0..half {
                let angle = angle_step * (k as f64);
                let (sin_a, cos_a) = angle.sin_cos();
                let u_re = re[start + k];
                let u_im = im[start + k];
                let v_re = re[start + k + half] * cos_a - im[start + k + half] * sin_a;
                let v_im = re[start + k + half] * sin_a + im[start + k + half] * cos_a;
                re[start + k] = u_re + v_re;
                im[start + k] = u_im + v_im;
                re[start + k + half] = u_re - v_re;
                im[start + k + half] = u_im - v_im;
            }
            start += len;
        }
        len <<= 1;
    }
}

/// Real-input STFT magnitude (or power) matching `torch.stft(..., return_complex=True).abs().pow(power)`.
///
/// Returns `(spec, n_freqs, n_frames)` in row-major `[n_freqs, n_frames]` layout.
pub fn stft_magnitude(
    signal: &[f32],
    n_fft: usize,
    win_length: usize,
    hop_length: usize,
    center: bool,
    pad_mode: StftPadMode,
    power: f32,
) -> Result<(Vec<f32>, usize, usize)> {
    if n_fft < 2 || win_length == 0 || win_length > n_fft || hop_length == 0 {
        return Err(Ltx25Error::Config(format!(
            "invalid STFT geometry: n_fft={n_fft}, win_length={win_length}, hop_length={hop_length}"
        )));
    }
    if signal.is_empty() {
        return Err(Ltx25Error::Config(
            "stft_magnitude requires non-empty input signal".into(),
        ));
    }
    if !power.is_finite() || power <= 0.0 {
        return Err(Ltx25Error::Config(format!(
            "stft_magnitude power ({power}) must be finite and > 0"
        )));
    }

    let padded: Vec<f64> = if center {
        let pad = n_fft / 2;
        if pad_mode == StftPadMode::Reflect && signal.len() <= pad {
            return Err(Ltx25Error::Config(format!(
                "stft_magnitude reflect padding ({pad}) requires signal length ({}) > {pad}",
                signal.len()
            )));
        }
        let padded_len = signal
            .len()
            .checked_add(2 * pad)
            .ok_or_else(|| Ltx25Error::Config("stft_magnitude padded length overflow".into()))?;
        let mut buf = vec![0.0f64; padded_len];
        let len = signal.len();
        for (i, slot) in buf.iter_mut().enumerate() {
            let signed = i as isize - pad as isize;
            let val = if signed >= 0 && (signed as usize) < len {
                f64::from(signal[signed as usize])
            } else {
                match pad_mode {
                    StftPadMode::Zero => 0.0,
                    StftPadMode::Replicate => {
                        let clamped = signed.clamp(0, (len - 1) as isize) as usize;
                        f64::from(signal[clamped])
                    }
                    StftPadMode::Reflect => {
                        let idx = if signed < 0 {
                            (-signed) as usize
                        } else {
                            (2 * (len as isize - 1) - signed) as usize
                        };
                        f64::from(signal[idx])
                    }
                }
            };
            *slot = val;
        }
        buf
    } else {
        if signal.len() < n_fft {
            return Err(Ltx25Error::Config(format!(
                "stft_magnitude with center=false requires signal length ({}) >= n_fft ({n_fft})",
                signal.len()
            )));
        }
        signal.iter().map(|&v| f64::from(v)).collect()
    };

    let n_frames = (padded.len() - n_fft) / hop_length + 1;
    let n_freqs = n_fft / 2 + 1;

    // Build center-padded periodic Hann window of length `n_fft`.
    let raw_win = hann_window_periodic(win_length);
    let mut window = vec![0.0f64; n_fft];
    let win_offset = (n_fft - win_length) / 2;
    window[win_offset..win_offset + win_length].copy_from_slice(&raw_win);

    let mut out = vec![0.0f32; n_freqs * n_frames];
    let use_radix2 = n_fft.is_power_of_two();
    let mut re = vec![0.0f64; n_fft];
    let mut im = vec![0.0f64; n_fft];
    let power_f64 = f64::from(power);

    for frame_idx in 0..n_frames {
        let start = frame_idx * hop_length;
        let frame = &padded[start..start + n_fft];
        if use_radix2 {
            for k in 0..n_fft {
                re[k] = frame[k] * window[k];
                im[k] = 0.0;
            }
            fft_radix2_in_place(&mut re, &mut im);
            for f in 0..n_freqs {
                let mag_sq = re[f] * re[f] + im[f] * im[f];
                let val = if (power_f64 - 1.0).abs() < 1e-12 {
                    mag_sq.sqrt()
                } else if (power_f64 - 2.0).abs() < 1e-12 {
                    mag_sq
                } else {
                    mag_sq.powf(0.5 * power_f64)
                };
                out[f * n_frames + frame_idx] = val as f32;
            }
        } else {
            let inv_n = -2.0 * PI / (n_fft as f64);
            for f in 0..n_freqs {
                let mut acc_re = 0.0f64;
                let mut acc_im = 0.0f64;
                let freq_step = inv_n * (f as f64);
                for n in 0..n_fft {
                    let sample = frame[n] * window[n];
                    let (sin_a, cos_a) = (freq_step * (n as f64)).sin_cos();
                    acc_re += sample * cos_a;
                    acc_im += sample * sin_a;
                }
                let mag_sq = acc_re * acc_re + acc_im * acc_im;
                let val = if (power_f64 - 1.0).abs() < 1e-12 {
                    mag_sq.sqrt()
                } else if (power_f64 - 2.0).abs() < 1e-12 {
                    mag_sq
                } else {
                    mag_sq.powf(0.5 * power_f64)
                };
                out[f * n_frames + frame_idx] = val as f32;
            }
        }
    }

    Ok((out, n_freqs, n_frames))
}

#[inline]
fn hz_to_mel_slaney(freq_hz: f64) -> f64 {
    const F_SP: f64 = 200.0 / 3.0;
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP; // 15.0
    let logstep = 6.4f64.ln() / 27.0;
    if freq_hz >= MIN_LOG_HZ {
        MIN_LOG_MEL + (freq_hz / MIN_LOG_HZ).ln() / logstep
    } else {
        freq_hz / F_SP
    }
}

#[inline]
fn mel_to_hz_slaney(mel: f64) -> f64 {
    const F_SP: f64 = 200.0 / 3.0;
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP; // 15.0
    let logstep = 6.4f64.ln() / 27.0;
    if mel >= MIN_LOG_MEL {
        MIN_LOG_HZ * (logstep * (mel - MIN_LOG_MEL)).exp()
    } else {
        F_SP * mel
    }
}

/// Slaney-scale, Slaney-area-normalized mel filterbank matrix `[n_mels, n_fft/2 + 1]` matching
/// `torchaudio.functional.melscale_fbanks(..., mel_scale="slaney", norm="slaney").T`.
pub fn slaney_mel_filterbank(
    sample_rate: u32,
    n_fft: usize,
    n_mels: usize,
    f_min: f64,
    f_max: f64,
) -> Result<Vec<f32>> {
    if sample_rate == 0 || n_fft < 2 || n_mels == 0 {
        return Err(Ltx25Error::Config(format!(
            "invalid slaney_mel_filterbank params: sr={sample_rate}, n_fft={n_fft}, n_mels={n_mels}"
        )));
    }
    let nyquist = f64::from(sample_rate) / 2.0;
    if !f_min.is_finite() || !f_max.is_finite() || f_min < 0.0 || f_max <= f_min || f_max > nyquist + 1e-6 {
        return Err(Ltx25Error::Config(format!(
            "invalid slaney_mel_filterbank frequency bounds [{f_min}, {f_max}] for nyquist {nyquist}"
        )));
    }

    let n_freqs = n_fft / 2 + 1;
    let m_min = hz_to_mel_slaney(f_min);
    let m_max = hz_to_mel_slaney(f_max);
    let n_pts = n_mels + 2;
    let mut f_pts = Vec::with_capacity(n_pts);
    for i in 0..n_pts {
        let frac = (i as f64) / ((n_pts - 1) as f64);
        f_pts.push(mel_to_hz_slaney(m_min + frac * (m_max - m_min)));
    }

    let mut all_freqs = Vec::with_capacity(n_freqs);
    for k in 0..n_freqs {
        all_freqs.push(nyquist * (k as f64) / ((n_freqs - 1) as f64));
    }

    let mut fb = vec![0.0f32; n_mels * n_freqs];
    for m in 0..n_mels {
        let f_left = f_pts[m];
        let f_center = f_pts[m + 1];
        let f_right = f_pts[m + 2];
        let down_denom = f_center - f_left;
        let up_denom = f_right - f_center;
        let enorm = 2.0 / (f_right - f_left);
        for (k, &freq) in all_freqs.iter().enumerate() {
            let lower = if down_denom > 0.0 {
                (freq - f_left) / down_denom
            } else {
                0.0
            };
            let upper = if up_denom > 0.0 {
                (f_right - freq) / up_denom
            } else {
                0.0
            };
            let w = lower.min(upper).max(0.0) * enorm;
            fb[m * n_freqs + k] = w as f32;
        }
    }

    Ok(fb)
}

// ============================================================================
// Top-Level Waveform -> Log-Mel Spectrogram Frontend
// ============================================================================

/// Convert channel-major PCM `[in_channels, in_samples]` at `in_sample_rate` into LTX-2.5
/// log-mel spectrogram `[1, config.channels, n_frames, config.n_mels]` (`f32`).
///
/// Matches `packages/ltx-2.5/ltx_2_5/mel.py::log_mel`:
/// 1. Resample from `in_sample_rate` to `config.sample_rate` (16 kHz) when different.
/// 2. Broadcast mono to stereo (or truncate channels > `config.channels`).
/// 3. Compute magnitude STFT -> Slaney mel filterbank -> `ln(max(mel, config.log_clamp_min))`.
/// 4. Transpose `[1, C, n_mels, n_frames]` -> `[1, C, n_frames, n_mels]`.
pub fn waveform_to_log_mel_f32(
    waveform: &[f32],
    in_channels: usize,
    in_sample_rate: u32,
    config: &Ltx25MelConfig,
) -> Result<(Vec<f32>, [usize; 4])> {
    config.validate()?;
    if in_channels == 0 {
        return Err(Ltx25Error::Config(
            "waveform_to_log_mel_f32 in_channels must be > 0".into(),
        ));
    }
    if in_sample_rate == 0 {
        return Err(Ltx25Error::Config(
            "waveform_to_log_mel_f32 in_sample_rate must be > 0".into(),
        ));
    }
    if waveform.is_empty() || !waveform.len().is_multiple_of(in_channels) {
        return Err(Ltx25Error::Config(format!(
            "waveform_to_log_mel_f32 waveform length ({}) must be non-empty and divisible by in_channels ({in_channels})",
            waveform.len()
        )));
    }

    let (resampled, resampled_len) = resample_waveform_with_params(
        waveform,
        in_channels,
        in_sample_rate,
        config.sample_rate,
        config.resample_window,
        config.resample_lowpass_filter_width,
        config.resample_rolloff,
    )?;

    let fb = slaney_mel_filterbank(
        config.sample_rate,
        config.n_fft,
        config.n_mels,
        config.f_min,
        config.f_max,
    )?;

    // Match `mel.py`: mono expands to all `config.channels`; otherwise take first `config.channels`
    // (or broadcast channel 0 when `in_channels < config.channels`).
    let mut channel_mels: Vec<Vec<f32>> = Vec::with_capacity(config.channels);
    let mut n_frames_opt: Option<usize> = None;

    let unique_channels = if in_channels < config.channels {
        if in_channels != 1 {
            return Err(Ltx25Error::Config(format!(
                "cannot expand in_channels={in_channels} to config.channels={} (only mono=1 expands)",
                config.channels
            )));
        }
        1usize
    } else {
        config.channels
    };

    let clamp_min = f64::from(config.log_clamp_min);
    for c in 0..unique_channels {
        let ch_sig = &resampled[c * resampled_len..(c + 1) * resampled_len];
        let (mag, n_freqs, n_frames) = stft_magnitude(
            ch_sig,
            config.n_fft,
            config.win_length,
            config.hop_length,
            config.center,
            config.pad_mode,
            config.power,
        )?;
        n_frames_opt = Some(n_frames);
        let mut log_mel_tf = vec![0.0f32; n_frames * config.n_mels];
        for t in 0..n_frames {
            for m in 0..config.n_mels {
                let fb_row = &fb[m * n_freqs..(m + 1) * n_freqs];
                let mut acc = 0.0f64;
                for k in 0..n_freqs {
                    acc += f64::from(fb_row[k]) * f64::from(mag[k * n_frames + t]);
                }
                log_mel_tf[t * config.n_mels + m] = acc.max(clamp_min).ln() as f32;
            }
        }
        channel_mels.push(log_mel_tf);
    }

    let n_frames = n_frames_opt.unwrap_or(0);
    let per_ch = n_frames * config.n_mels;
    let mut out = Vec::with_capacity(config.channels * per_ch);
    for c in 0..config.channels {
        let src_ch = if c < channel_mels.len() { c } else { 0 };
        out.extend_from_slice(&channel_mels[src_ch]);
    }

    Ok((out, [1, config.channels, n_frames, config.n_mels]))
}

/// Convenience wrapper uploading the `[1, channels, n_frames, n_mels]` strict-F32 log-mel
/// spectrogram directly into a [`StepCtx`] scratch [`Tensor`].
pub fn waveform_to_log_mel_tensor(
    ctx: &StepCtx,
    waveform: &[f32],
    in_channels: usize,
    in_sample_rate: u32,
    config: &Ltx25MelConfig,
) -> Result<Tensor> {
    let (vals, shape) = waveform_to_log_mel_f32(waveform, in_channels, in_sample_rate, config)?;
    Ok(ctx.from_host_f32(&vals, shape)?)
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use strassen::kernels::SmArch;
    use strassen::v1::engine::Engine;

    #[test]
    fn bessel_i0_matches_reference_values() {
        assert!((bessel_i0(0.0) - 1.0).abs() < 1e-14);
        assert!((bessel_i0(1.0) - 1.266_065_877_752_008_4).abs() < 1e-14);
        assert!((bessel_i0(5.0) - 27.239_871_823_604_442).abs() < 1e-13);
        assert!((bessel_i0(10.0) - 2_815.716_628_466_254_4).abs() < 1e-11);
    }

    #[test]
    fn kaiser_sinc_resample_zeroes_out_of_window_taps() {
        // 48 kHz -> 16 kHz (orig_r = 3, new_r = 1), rolloff = 0.99, lfw = 6 -> width = 19,
        // kernel_len = 41. Outer taps have |t| >= lfw and must be strictly 0.0 (even when beta=0).
        for beta in [0.0, LTX25_RESAMPLE_KAISER_DEFAULT_BETA] {
            let (kernels, width, kernel_len) = build_sinc_resample_kernels(
                3,
                1,
                ResampleWindow::Kaiser { beta },
                LTX25_RESAMPLE_DEFAULT_LOWPASS_FILTER_WIDTH,
                LTX25_RESAMPLE_DEFAULT_ROLLOFF,
            )
            .expect("kaiser resample kernels");
            assert_eq!(kernels.len(), kernel_len);
            let lfw = LTX25_RESAMPLE_DEFAULT_LOWPASS_FILTER_WIDTH as f64;
            let base_freq = LTX25_RESAMPLE_DEFAULT_ROLLOFF;
            let mut saw_outer = false;
            for (j, &tap) in kernels.iter().enumerate() {
                let t = ((j as isize - width as isize) as f64 / 3.0) * base_freq;
                if t.abs() >= lfw {
                    saw_outer = true;
                    assert_eq!(
                        tap, 0.0,
                        "Kaiser(beta={beta}) leaked non-zero out-of-window tap at j={j}, t={t}: {tap}"
                    );
                }
            }
            assert!(saw_outer, "expected at least one out-of-window tap to test");
        }
    }

    #[test]
    fn kaiser_sinc_filter1d_symmetric_unit_dc_sum() {
        let f = kaiser_sinc_filter1d(0.25, 0.3, 12).expect("kaiser filter");
        assert_eq!(f.len(), 12);
        let sum: f64 = f.iter().map(|&v| f64::from(v)).sum();
        assert!((sum - 1.0).abs() < 1e-5, "sum={sum}");
        for i in 0..6 {
            assert!(
                (f[i] - f[11 - i]).abs() < 1e-6,
                "asymmetric at {i}: {} vs {}",
                f[i],
                f[11 - i]
            );
        }
        let z = kaiser_sinc_filter1d(0.0, 0.3, 12).expect("zero cutoff");
        assert!(z.iter().all(|&v| v == 0.0));
        assert!(kaiser_sinc_filter1d(0.25, 0.3, 0).is_err());
        assert!(kaiser_sinc_filter1d(0.6, 0.3, 12).is_err());

        // Exact numerical parity against PyTorch `vocoder.py::kaiser_sinc_filter1d(0.25, 0.3, 12)`.
        let expected_torch: [f32; 12] = [
            0.002_029_0,
            0.009_389_5,
            -0.025_543_5,
            -0.057_657_4,
            0.128_572_6,
            0.443_209_8,
            0.443_209_8,
            0.128_572_6,
            -0.057_657_4,
            -0.025_543_5,
            0.009_389_5,
            0.002_029_0,
        ];
        for (i, (&got, &exp)) in f.iter().zip(expected_torch.iter()).enumerate() {
            assert!(
                (got - exp).abs() < 1e-6,
                "kaiser_sinc_filter1d[{i}]: got {got}, expected {exp}"
            );
        }
    }

    #[test]
    fn stft_magnitude_matches_pytorch_golden_values() {
        let n = 1600usize;
        let x: Vec<f32> = (0..n)
            .map(|i| (2.0 * PI * 440.0 * (i as f64) / 16_000.0).sin() as f32)
            .collect();
        let (spec, n_freqs, n_frames) =
            stft_magnitude(&x, 1024, 1024, 160, true, StftPadMode::Reflect, 1.0)
                .expect("stft_magnitude");
        assert_eq!((n_freqs, n_frames), (513, 11));
        // Exact PyTorch `torch.stft(..., n_fft=1024, hop_length=160, hann_window(1024), center=True, reflect).abs()`
        // at frame 5, bins 26..31.
        let expected = [4.957_85f32, 97.922_43, 251.801_45, 158.744_08, 8.943_53];
        for (off, &exp) in expected.iter().enumerate() {
            let bin = 26 + off;
            let got = spec[bin * n_frames + 5];
            assert!(
                (got - exp).abs() < 1e-3,
                "stft bin {bin} frame 5: got {got}, expected {exp}"
            );
        }
    }

    #[test]
    fn resample_waveform_preserves_dc_and_inband_sine_for_hann_and_kaiser() {
        // 48 kHz -> 16 kHz (3:1 downsample) of a 440 Hz tone + DC offset.
        let sr_in = 48_000u32;
        let sr_out = 16_000u32;
        let n_in = 4800usize; // 0.1s
        let mut x = Vec::with_capacity(n_in);
        for i in 0..n_in {
            let t = (i as f64) / f64::from(sr_in);
            x.push((0.3 + 0.5 * (2.0 * PI * 440.0 * t).sin()) as f32);
        }

        for window in [
            ResampleWindow::Hann,
            ResampleWindow::Kaiser {
                beta: LTX25_RESAMPLE_KAISER_DEFAULT_BETA,
            },
        ] {
            let (y, n_out) =
                resample_waveform(&x, 1, sr_in, sr_out, window).expect("resample 48k->16k");
            assert_eq!(n_out, 1600);
            assert_eq!(y.len(), 1600);
            // Interior samples (away from boundary transient) match analytical 440 Hz + 0.3 DC.
            let mut max_err = 0.0f32;
            for (i, &yi) in y.iter().enumerate().take(1536).skip(64) {
                let t = (i as f64) / f64::from(sr_out);
                let expected = (0.3 + 0.5 * (2.0 * PI * 440.0 * t).sin()) as f32;
                max_err = max_err.max((yi - expected).abs());
            }
            assert!(
                max_err < 2e-3,
                "window={window:?} interior resampling error too large: {max_err}"
            );
        }

        // Identity sample rate is an exact copy.
        let (id, n_id) =
            resample_waveform(&x, 1, sr_in, sr_in, ResampleWindow::Hann).expect("identity");
        assert_eq!(n_id, n_in);
        assert_eq!(id, x);
    }

    #[test]
    fn slaney_mel_filterbank_invariants() {
        let fb = slaney_mel_filterbank(16_000, 1024, 64, 0.0, 8000.0).expect("slaney fb");
        let n_freqs = 513usize;
        assert_eq!(fb.len(), 64 * n_freqs);
        assert!(fb.iter().all(|&v| v.is_finite() && v >= 0.0));
        // Every mel filter has non-zero support and monotonically non-decreasing peak frequency.
        let mut prev_peak = 0usize;
        for m in 0..64 {
            let row = &fb[m * n_freqs..(m + 1) * n_freqs];
            let (peak_bin, &peak_val) = row
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .expect("non-empty row");
            assert!(peak_val > 0.0, "empty mel filter {m}");
            assert!(
                peak_bin >= prev_peak,
                "non-monotone mel peak at bin {m}: {peak_bin} < {prev_peak}"
            );
            prev_peak = peak_bin;
        }
    }

    #[test]
    fn waveform_to_log_mel_mono_stereo_silence_and_tone() {
        let cfg = Ltx25MelConfig::ltx25();
        let n_samples = 16_000usize; // 1.0s at 16 kHz -> 101 frames (16000 / 160 + 1)

        // 1. Silence -> exact floor ln(1e-5) everywhere, mono duplicated to stereo.
        let silence = vec![0.0f32; n_samples];
        let (mel_s, shape_s) =
            waveform_to_log_mel_f32(&silence, 1, 16_000, &cfg).expect("silence mel");
        assert_eq!(shape_s, [1, 2, 101, 64]);
        let expected_floor = LTX25_MEL_LOG_CLAMP_MIN.ln();
        assert!(mel_s.iter().all(|&v| (v - expected_floor).abs() < 1e-5));

        // 2. Stereo with different frequencies per channel (440 Hz left, 3000 Hz right) at 48 kHz.
        let n_48k = 48_000usize;
        let mut stereo = vec![0.0f32; 2 * n_48k];
        for i in 0..n_48k {
            let t = (i as f64) / 48_000.0;
            stereo[i] = (2.0 * PI * 440.0 * t).sin() as f32;
            stereo[n_48k + i] = (2.0 * PI * 3000.0 * t).sin() as f32;
        }
        let engine = Engine::cpu(SmArch::Sm89);
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 4 * 1024 * 1024).expect("step ctx");
        let mel_t =
            waveform_to_log_mel_tensor(&ctx, &stereo, 2, 48_000, &cfg).expect("stereo mel tensor");
        assert_eq!(mel_t.shape(), &[1, 2, 101, 64]);
        let vals = ctx.to_host_f32(&mel_t).expect("host f32");
        assert!(vals.iter().all(|v| v.is_finite()));

        // Mid-frame peak mel bin on right channel (3000 Hz) must be strictly higher than left (440 Hz).
        let frame = 50usize;
        let left_slice = &vals[frame * 64..(frame + 1) * 64];
        let right_slice = &vals[(101 + frame) * 64..(101 + frame + 1) * 64];
        let left_peak = left_slice
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        let right_peak = right_slice
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert!(
            right_peak > left_peak + 10,
            "expected 3kHz peak ({right_peak}) >> 440Hz peak ({left_peak})"
        );
    }

    #[test]
    fn mel_config_and_input_validation_rejects_invalid_inputs() {
        let mut bad = Ltx25MelConfig::ltx25();
        bad.n_fft = 1;
        assert!(bad.validate().is_err());

        let mut bad_hop = Ltx25MelConfig::ltx25();
        bad_hop.hop_length = 0;
        assert!(bad_hop.validate().is_err());

        let mut bad_freq = Ltx25MelConfig::ltx25();
        bad_freq.f_min = 9000.0;
        assert!(bad_freq.validate().is_err());

        let cfg = Ltx25MelConfig::ltx25();
        // Empty waveform
        assert!(waveform_to_log_mel_f32(&[], 1, 16_000, &cfg).is_err());
        // Odd length for 2 channels
        assert!(waveform_to_log_mel_f32(&[0.0; 1025], 2, 16_000, &cfg).is_err());
        // Signal too short for center reflect padding (pad = 512)
        assert!(waveform_to_log_mel_f32(&[0.0; 100], 1, 16_000, &cfg).is_err());
    }
}
