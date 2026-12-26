//! Pure-Rust audio DSP shared across `minimax-h3`, `ltx-2.5`, and `kandinsky-6`.

use std::f64::consts::PI;
use serde::{Deserialize, Serialize};
use crate::{MediaError, Result};

pub const DEFAULT_RESAMPLE_LOWPASS_FILTER_WIDTH: usize = 6;
pub const DEFAULT_RESAMPLE_ROLLOFF: f64 = 0.99;
pub const KAISER_DEFAULT_BETA: f64 = 14.769_656_459_379_492;

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResampleWindow { #[default] Hann, Kaiser { beta: f64 }, Linear }

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StftPadMode { #[default] Reflect, Zero, Replicate }

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LogMelConfig {
    pub sample_rate: u32, pub n_fft: usize, pub win_length: usize, pub hop_length: usize,
    pub n_mels: usize, pub channels: usize, pub f_min: f64, pub f_max: f64,
    pub power: f32, pub center: bool, pub pad_mode: StftPadMode, pub log_clamp_min: f32,
    pub resample_window: ResampleWindow, pub resample_lowpass_filter_width: usize, pub resample_rolloff: f64,
}
impl Default for LogMelConfig { fn default() -> Self { Self::ltx25_16k() } }
impl LogMelConfig {
    pub fn ltx25_16k() -> Self {
        Self { sample_rate: 16_000, n_fft: 1024, win_length: 1024, hop_length: 160, n_mels: 64, channels: 2, f_min: 0.0, f_max: 8_000.0, power: 1.0, center: true, pad_mode: StftPadMode::Reflect, log_clamp_min: 1e-5, resample_window: ResampleWindow::Hann, resample_lowpass_filter_width: DEFAULT_RESAMPLE_LOWPASS_FILTER_WIDTH, resample_rolloff: DEFAULT_RESAMPLE_ROLLOFF }
    }
    pub fn validate(&self) -> Result<()> {
        let bad_k = matches!(self.resample_window, ResampleWindow::Kaiser { beta } if !beta.is_finite() || beta < 0.0);
        if self.sample_rate == 0 || self.n_fft < 2 || self.win_length == 0 || self.win_length > self.n_fft || self.hop_length == 0
            || self.n_mels == 0 || self.channels == 0 || bad_k || !self.f_min.is_finite() || !self.f_max.is_finite()
            || self.f_min < 0.0 || self.f_max <= self.f_min || self.f_max > f64::from(self.sample_rate) / 2.0 + 1e-6
            || !self.power.is_finite() || self.power <= 0.0 || !self.log_clamp_min.is_finite() || self.log_clamp_min <= 0.0
            || self.resample_lowpass_filter_width == 0 || !self.resample_rolloff.is_finite() || self.resample_rolloff <= 0.0 || self.resample_rolloff > 1.0
        { return Err(MediaError::Config(format!("invalid LogMelConfig: {self:?}"))); }
        Ok(())
    }
}

/// Zero-order modified Bessel function `I_0(x)` evaluated in `f64` to machine precision.
pub fn bessel_i0(x: f64) -> f64 {
    let (half_sq, mut term, mut sum) = (0.25 * x * x, 1.0f64, 1.0f64);
    for k in 1..=64 { term *= half_sq / ((k * k) as f64); sum += term; if term <= sum * 1e-16 { break; } }
    sum
}
#[inline]
fn sinc_f64(x: f64) -> f64 { if x == 0.0 { 1.0 } else { (PI * x).sin() / (PI * x) } }

/// Kaiser-windowed sinc low-pass filter matching Diffusers / `alias-free-torch`.
pub fn kaiser_sinc_filter1d(cutoff: f64, half_width: f64, kernel_size: usize) -> Result<Vec<f32>> {
    if kernel_size == 0 || !cutoff.is_finite() || !(0.0..=0.5).contains(&cutoff) || !half_width.is_finite() || half_width < 0.0 {
        return Err(MediaError::Config(format!("invalid kaiser_sinc_filter1d({cutoff}, {half_width}, {kernel_size})")));
    }
    if cutoff == 0.0 { return Ok(vec![0.0; kernel_size]); }
    let half = (kernel_size / 2) as f64;
    let amp = 2.285 * (half - 1.0) * PI * (4.0 * half_width) + 7.95;
    let beta = if amp > 50.0 { 0.1102 * (amp - 8.7) } else if amp >= 21.0 { 0.5842 * (amp - 21.0).powf(0.4) + 0.07886 * (amp - 21.0) } else { 0.0 };
    let (i0_b, even, mut sum) = (bessel_i0(beta), kernel_size.is_multiple_of(2), 0.0f64);
    let taps: Vec<f64> = (0..kernel_size).map(|n| {
        let win = if kernel_size == 1 { 1.0 } else { let r = 2.0 * (n as f64) / ((kernel_size - 1) as f64) - 1.0; bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / i0_b };
        let v = 2.0 * cutoff * win * sinc_f64(2.0 * cutoff * ((n as f64) - half + if even { 0.5 } else { 0.0 }));
        sum += v; v
    }).collect();
    let inv = if sum != 0.0 { 1.0 / sum } else { 0.0 };
    Ok(taps.into_iter().map(|v| (v * inv) as f32).collect())
}

/// Periodic Hann window matching `torch.hann_window(n, periodic=True)`.
pub fn hann_window_periodic(n: usize) -> Vec<f32> {
    if n <= 1 { return vec![1.0; n]; }
    (0..n).map(|i| (0.5 * (1.0 - (2.0 * PI * (i as f64) / (n as f64)).cos())) as f32).collect()
}

/// In-place radix-2 Cooley-Tukey complex FFT on `f64` slices (`n` power of two).
pub fn fft_radix2_in_place_f64(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    assert!(n == im.len() && (n == 0 || n.is_power_of_two()), "FFT length must be power of 2");
    if n <= 1 { return; }
    let mut j = 0usize;
    for i in 1..n { let mut bit = n >> 1; while (j & bit) != 0 { j ^= bit; bit >>= 1; } j ^= bit; if i < j { re.swap(i, j); im.swap(i, j); } }
    let mut len = 2usize;
    while len <= n {
        let (half, step) = (len >> 1, -2.0 * PI / (len as f64));
        for start in (0..n).step_by(len) { for k in 0..half {
            let ((s, c), ur, ui, rh, ih) = ((step * (k as f64)).sin_cos(), re[start + k], im[start + k], re[start + k + half], im[start + k + half]);
            let (vr, vi) = (rh * c - ih * s, rh * s + ih * c);
            (re[start + k], im[start + k], re[start + k + half], im[start + k + half]) = (ur + vr, ui + vi, ur - vr, ui - vi);
        }}
        len <<= 1;
    }
}

/// In-place radix-2 Cooley-Tukey complex FFT on `f32` slices (computed in `f64` precision).
pub fn fft_radix2_in_place(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    assert!(n == im.len() && (n == 0 || n.is_power_of_two()), "FFT length must be power of 2");
    if n <= 1 { return; }
    let (mut r64, mut i64): (Vec<f64>, Vec<f64>) = (re.iter().map(|&v| f64::from(v)).collect(), im.iter().map(|&v| f64::from(v)).collect());
    fft_radix2_in_place_f64(&mut r64, &mut i64);
    for k in 0..n { (re[k], im[k]) = (r64[k] as f32, i64[k] as f32); }
}

/// Real-input STFT magnitude/power `[n_freqs, n_frames]` matching `torch.stft(...).abs().pow(power)`.
pub fn stft_magnitude(
    signal: &[f32], n_fft: usize, win_length: usize, hop_length: usize, center: bool, pad_mode: StftPadMode, power: f32,
) -> Result<(Vec<f32>, usize, usize)> {
    if n_fft < 2 || win_length == 0 || win_length > n_fft || hop_length == 0 || signal.is_empty() || !power.is_finite() || power <= 0.0 {
        return Err(MediaError::Config("invalid stft_magnitude parameters".into()));
    }
        let padded: Vec<f64> = if center {
        let (pad, len) = (n_fft / 2, signal.len());
        if pad_mode == StftPadMode::Reflect && len <= pad { return Err(MediaError::Config("signal too short for reflect pad".into())); }
        (0..len + 2 * pad).map(|i| {
            let s = i as isize - pad as isize;
            if s >= 0 && (s as usize) < len { f64::from(signal[s as usize]) } else { match pad_mode {
                StftPadMode::Zero => 0.0,
                StftPadMode::Replicate => f64::from(signal[s.clamp(0, (len - 1) as isize) as usize]),
                StftPadMode::Reflect => f64::from(signal[(if s < 0 { -s } else { 2 * (len as isize - 1) - s }) as usize]),
            }}
        }).collect()
    } else if signal.len() < n_fft { return Err(MediaError::Config("center=false requires signal.len() >= n_fft".into())); }
    else { signal.iter().map(|&v| f64::from(v)).collect() };
    let (n_frames, n_freqs, p64) = ((padded.len() - n_fft) / hop_length + 1, n_fft / 2 + 1, f64::from(power));
    let mut window = vec![0.0f64; n_fft];
    for (i, &w) in hann_window_periodic(win_length).iter().enumerate() { window[(n_fft - win_length) / 2 + i] = f64::from(w); }
    let (mut out, mut re, mut im) = (vec![0.0f32; n_freqs * n_frames], vec![0.0f64; n_fft], vec![0.0f64; n_fft]);
    let mag_pow = |msq: f64| (if (p64 - 1.0).abs() < 1e-12 { msq.sqrt() } else if (p64 - 2.0).abs() < 1e-12 { msq } else { msq.powf(0.5 * p64) }) as f32;
    for fi in 0..n_frames {
        let frame = &padded[fi * hop_length..fi * hop_length + n_fft];
        if n_fft.is_power_of_two() {
            for k in 0..n_fft { (re[k], im[k]) = (frame[k] * window[k], 0.0); }
            fft_radix2_in_place_f64(&mut re, &mut im);
            for f in 0..n_freqs { out[f * n_frames + fi] = mag_pow(re[f] * re[f] + im[f] * im[f]); }
        } else {
            let inv_n = -2.0 * PI / (n_fft as f64);
            for f in 0..n_freqs { let (ar, ai) = (0..n_fft).fold((0.0, 0.0), |(ar, ai), n| { let ((s, c), w) = ((inv_n * (f as f64) * (n as f64)).sin_cos(), frame[n] * window[n]); (ar + w * c, ai + w * s) }); out[f * n_frames + fi] = mag_pow(ar * ar + ai * ai); }
        }
    }
    Ok((out, n_freqs, n_frames))
}

/// Slaney-scale, Slaney-area-normalized mel filterbank `[n_mels, n_fft / 2 + 1]`.
pub fn slaney_mel_filterbank(sample_rate: u32, n_fft: usize, n_mels: usize, f_min: f64, f_max: f64) -> Result<Vec<f32>> {
    const F_SP: f64 = 200.0 / 3.0;
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP;
    let nyq = f64::from(sample_rate) / 2.0;
    if sample_rate == 0 || n_fft < 2 || n_mels == 0 || !f_min.is_finite() || !f_max.is_finite() || f_min < 0.0 || f_max <= f_min || f_max > nyq + 1e-6 {
        return Err(MediaError::Config("invalid slaney_mel_filterbank parameters".into()));
    }
    let logstep = 6.4f64.ln() / 27.0;
    let (to_mel, to_hz) = (|hz: f64| if hz >= MIN_LOG_HZ { MIN_LOG_MEL + (hz / MIN_LOG_HZ).ln() / logstep } else { hz / F_SP }, |m: f64| if m >= MIN_LOG_MEL { MIN_LOG_HZ * (logstep * (m - MIN_LOG_MEL)).exp() } else { F_SP * m });
    let (n_freqs, m0, m1) = (n_fft / 2 + 1, to_mel(f_min), to_mel(f_max));
    let f_pts: Vec<f64> = (0..n_mels + 2).map(|i| to_hz(m0 + (i as f64) / ((n_mels + 1) as f64) * (m1 - m0))).collect();
    let freqs: Vec<f64> = (0..n_freqs).map(|k| nyq * (k as f64) / ((n_freqs - 1) as f64)).collect();
    let mut fb = vec![0.0f32; n_mels * n_freqs];
    for m in 0..n_mels {
        let (fl, fc, fr) = (f_pts[m], f_pts[m + 1], f_pts[m + 2]);
        let (dn, up, enorm) = (fc - fl, fr - fc, 2.0 / (fr - fl));
        for (k, &f) in freqs.iter().enumerate() { fb[m * n_freqs + k] = ((if dn > 0.0 { (f - fl) / dn } else { 0.0 }).min(if up > 0.0 { (fr - f) / up } else { 0.0 }).max(0.0) * enorm) as f32; }
    }
    Ok(fb)
}

/// Resample channel-major `[channels, samples]` audio from `orig_freq` to `new_freq`.
pub fn resample_waveform(waveform: &[f32], channels: usize, orig_freq: u32, new_freq: u32, window: ResampleWindow) -> Result<(Vec<f32>, usize)> {
    resample_waveform_with_params(waveform, channels, orig_freq, new_freq, window, DEFAULT_RESAMPLE_LOWPASS_FILTER_WIDTH, DEFAULT_RESAMPLE_ROLLOFF)
}

/// Resample channel-major `[channels, samples]` audio with explicit sinc filter width & rolloff.
pub fn resample_waveform_with_params(
    waveform: &[f32], channels: usize, orig_freq: u32, new_freq: u32, window: ResampleWindow, lowpass_filter_width: usize, rolloff: f64,
) -> Result<(Vec<f32>, usize)> {
    let bad_k = matches!(window, ResampleWindow::Kaiser { beta } if !beta.is_finite() || beta < 0.0);
    if channels == 0 || orig_freq == 0 || new_freq == 0 || !waveform.len().is_multiple_of(channels) || lowpass_filter_width == 0 || !rolloff.is_finite() || rolloff <= 0.0 || rolloff > 1.0 || bad_k {
        return Err(MediaError::Config("invalid resample_waveform parameters".into()));
    }
    let orig_len = waveform.len() / channels;
    if orig_len == 0 || orig_freq == new_freq { return Ok((waveform.to_vec(), orig_len)); }
    let (mut a, mut b) = (u64::from(orig_freq), u64::from(new_freq));
    while b != 0 { (a, b) = (b, a % b); }
    let (orig_r, new_r) = ((u64::from(orig_freq) / a) as usize, (u64::from(new_freq) / a) as usize);
    let target_len = (new_r as u128 * orig_len as u128).div_ceil(orig_r as u128) as usize;
    let mut out = vec![0.0f32; channels.checked_mul(target_len).ok_or_else(|| MediaError::Geometry("resample overflow".into()))?];
    if matches!(window, ResampleWindow::Linear) {
        let ratio = f64::from(orig_freq) / f64::from(new_freq);
        for c in 0..channels {
            let (src, dst) = (&waveform[c * orig_len..(c + 1) * orig_len], &mut out[c * target_len..(c + 1) * target_len]);
            for (k, slot) in dst.iter_mut().enumerate() {
                let pos = ((k as f64) * ratio).min((orig_len - 1) as f64);
                let (i0, f) = (pos.floor() as usize, pos - pos.floor());
                *slot = (f64::from(src[i0]) * (1.0 - f) + f64::from(src[(i0 + 1).min(orig_len - 1)]) * f) as f32;
            }
        }
        return Ok((out, target_len));
    }
    let base_freq = (orig_r.min(new_r) as f64) * rolloff;
    let width = ((lowpass_filter_width as f64) * (orig_r as f64) / base_freq).ceil() as usize;
    let (klen, lfw, scale, i0_b) = (2 * width + orig_r, lowpass_filter_width as f64, base_freq / (orig_r as f64), match window { ResampleWindow::Kaiser { beta } => bessel_i0(beta), _ => 1.0 });
    let mut kernels = vec![0.0f64; new_r * klen];
    for p in 0..new_r {
        for (j, slot) in kernels[p * klen..(p + 1) * klen].iter_mut().enumerate() {
            let t = (-(p as f64) / (new_r as f64) + (j as isize - width as isize) as f64 / (orig_r as f64)) * base_freq;
            if t.abs() >= lfw { continue; }
            let w = match window { ResampleWindow::Hann => (t * PI / lfw / 2.0).cos().powi(2), ResampleWindow::Kaiser { beta } => bessel_i0(beta * (1.0 - (t / lfw).powi(2)).max(0.0).sqrt()) / i0_b, ResampleWindow::Linear => unreachable!() };
            *slot = sinc_f64(t) * w * scale;
        }
    }
    for c in 0..channels {
        let (src, dst) = (&waveform[c * orig_len..(c + 1) * orig_len], &mut out[c * target_len..(c + 1) * target_len]);
        for (k, slot) in dst.iter_mut().enumerate() {
            let (krow, base) = (&kernels[(k % new_r) * klen..((k % new_r) + 1) * klen], (k / new_r) * orig_r);
            let (j0, j1) = (width.saturating_sub(base), klen.min((width + orig_len).saturating_sub(base)));
            *slot = krow.iter().enumerate().take(j1).skip(j0).map(|(j, &kv)| f64::from(src[base + j - width]) * kv).sum::<f64>() as f32;
        }
    }
    Ok((out, target_len))
}

pub(crate) fn resample_stereo_planar(left: &[f32], right: &[f32], from_sr: u32, to_sr: u32) -> Result<(Vec<f32>, Vec<f32>)> {
    let n = left.len().min(right.len());
    let mut planar = Vec::with_capacity(n * 2);
    planar.extend_from_slice(&left[..n]); planar.extend_from_slice(&right[..n]);
    let (res, out_n) = resample_waveform(&planar, 2, from_sr, to_sr, ResampleWindow::Hann)?;
    Ok((res[..out_n].to_vec(), res[out_n..2 * out_n].to_vec()))
}

/// Convert channel-major PCM `[in_channels, in_samples]` into `[1, config.channels, n_frames, n_mels]`.
pub fn waveform_to_log_mel_f32(waveform: &[f32], in_channels: usize, in_sample_rate: u32, config: &LogMelConfig) -> Result<(Vec<f32>, [usize; 4])> {
    config.validate()?;
    if in_channels == 0 || in_sample_rate == 0 || waveform.is_empty() || !waveform.len().is_multiple_of(in_channels) {
        return Err(MediaError::Config("invalid waveform_to_log_mel_f32 input".into()));
    }
    let (resampled, res_len) = resample_waveform_with_params(waveform, in_channels, in_sample_rate, config.sample_rate, config.resample_window, config.resample_lowpass_filter_width, config.resample_rolloff)?;
    let fb = slaney_mel_filterbank(config.sample_rate, config.n_fft, config.n_mels, config.f_min, config.f_max)?;
    let unique = if in_channels < config.channels {
        if in_channels != 1 { return Err(MediaError::Config("only mono expands to multi-channel mel".into())); } 1
    } else { config.channels };
    let (mut ch_mels, mut n_frames) = (Vec::with_capacity(unique), 0usize);
    for c in 0..unique {
        let (mag, n_freqs, nf) = stft_magnitude(&resampled[c * res_len..(c + 1) * res_len], config.n_fft, config.win_length, config.hop_length, config.center, config.pad_mode, config.power)?;
        n_frames = nf;
        let mut mel_tf = vec![0.0f32; nf * config.n_mels];
        for t in 0..nf { for m in 0..config.n_mels {
            let acc: f64 = fb[m * n_freqs..(m + 1) * n_freqs].iter().enumerate().map(|(k, &w)| f64::from(w) * f64::from(mag[k * nf + t])).sum();
            mel_tf[t * config.n_mels + m] = acc.max(f64::from(config.log_clamp_min)).ln() as f32;
        }}
        ch_mels.push(mel_tf);
    }
    let mut out = Vec::with_capacity(config.channels * n_frames * config.n_mels);
    for c in 0..config.channels { out.extend_from_slice(&ch_mels[c.min(ch_mels.len() - 1)]); }
    Ok((out, [1, config.channels, n_frames, config.n_mels]))
}

/// Configuration for [`preprocess_voice_timbre_reference`].
///
/// Tuned for voice-timbre cloning references (e.g. MiniMax-H3 `<Audio N>` with `lends_voice == true`):
/// strips dead leading/trailing silence, selects the cleanest contiguous 6.5–8.0 s voiced window
/// when longer than 8.0 s, normalizes active-voiced RMS to `-18 dBFS` (capped at `+24 dB` boost),
/// and softly limits peaks above `-3 dBFS` toward a `-1 dBTP` (`0.891`) ceiling.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VoiceTimbrePrepConfig {
    /// Leading/trailing silence gate threshold in dBFS (default `-40.0`).
    pub trim_threshold_db: f64,
    /// Guard margin retained before first and after last active frame in ms (default `50.0`).
    pub trim_margin_ms: f64,
    /// Analysis frame size in ms for RMS energy and voiced activity (default `20.0`).
    pub frame_ms: f64,
    /// Minimum duration in seconds for sliding voiced-window selection when trimming clips longer
    /// than `max_duration_s` (default `6.5`).
    pub min_window_s: f64,
    /// Maximum output duration in seconds; trimmed clips `<= max_duration_s` are kept whole (default `8.0`).
    pub max_duration_s: f64,
    /// Energy threshold in dBFS for active voiced frames in window scoring & RMS measurement (default `-38.0`).
    pub voiced_threshold_db: f64,
    /// Raised-cosine fade-in / fade-out length in ms applied at output boundaries (default `15.0`).
    pub fade_ms: f64,
    /// Target active-voiced RMS level in dBFS (default `-18.0`).
    pub target_rms_db: f64,
    /// Maximum positive gain boost in dB so silent / noisy inputs are never blown up (default `24.0`).
    pub max_gain_db: f64,
    /// Soft peak-limiter `tanh` knee onset in dBFS (default `-3.0`).
    pub limiter_knee_db: f64,
    /// Soft peak-limiter asymptotic ceiling in dBFS / dBTP (default `-1.0`, ~`0.89125`).
    pub limiter_ceiling_db: f64,
}

impl Default for VoiceTimbrePrepConfig {
    fn default() -> Self {
        Self {
            trim_threshold_db: -40.0,
            trim_margin_ms: 50.0,
            frame_ms: 20.0,
            min_window_s: 6.5,
            max_duration_s: 8.0,
            voiced_threshold_db: -38.0,
            fade_ms: 15.0,
            target_rms_db: -18.0,
            max_gain_db: 24.0,
            limiter_knee_db: -3.0,
            limiter_ceiling_db: -1.0,
        }
    }
}

impl VoiceTimbrePrepConfig {
    pub fn validate(&self) -> Result<()> {
        if !self.trim_threshold_db.is_finite()
            || !self.trim_margin_ms.is_finite()
            || self.trim_margin_ms < 0.0
            || !self.frame_ms.is_finite()
            || self.frame_ms <= 0.0
            || !self.min_window_s.is_finite()
            || self.min_window_s <= 0.0
            || !self.max_duration_s.is_finite()
            || self.max_duration_s < self.min_window_s
            || !self.voiced_threshold_db.is_finite()
            || !self.fade_ms.is_finite()
            || self.fade_ms < 0.0
            || !self.target_rms_db.is_finite()
            || !self.max_gain_db.is_finite()
            || self.max_gain_db < 0.0
            || !self.limiter_knee_db.is_finite()
            || !self.limiter_ceiling_db.is_finite()
            || self.limiter_ceiling_db > 0.0
            || self.limiter_knee_db >= self.limiter_ceiling_db
        {
            return Err(MediaError::Config(format!("invalid VoiceTimbrePrepConfig: {self:?}")));
        }
        Ok(())
    }
}

/// Summary metrics emitted by [`preprocess_voice_timbre_reference`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiceTimbrePrepStats {
    pub orig_samples: usize,
    pub out_samples: usize,
    pub sample_rate: u32,
    pub window_start_sample: usize,
    pub window_end_sample: usize,
    pub orig_rms_db: f64,
    pub input_voiced_rms_db: f64,
    pub out_rms_db: f64,
    pub out_voiced_rms_db: f64,
    pub applied_gain_db: f64,
    pub out_peak: f32,
    pub voiced_fraction: f64,
    pub was_silent: bool,
}

/// Preprocessed stereo voice-timbre reference PCM and diagnostics.
#[derive(Debug, Clone, PartialEq)]
pub struct PreprocessedVoiceTimbre {
    pub left: Vec<f32>,
    pub right: Vec<f32>,
    pub stats: VoiceTimbrePrepStats,
}

#[inline]
fn db_to_lin(db: f64) -> f64 {
    10.0_f64.powf(db / 20.0)
}

#[inline]
fn lin_to_db(rms: f64) -> f64 {
    if rms > 0.0 { 20.0 * rms.log10() } else { f64::NEG_INFINITY }
}

#[inline]
fn finite_f64(x: f32) -> f64 {
    if x.is_finite() { f64::from(x) } else { 0.0 }
}

fn stereo_sum_sq_range(left: &[f32], right: &[f32], start: usize, end: usize) -> f64 {
    left[start..end]
        .iter()
        .zip(&right[start..end])
        .map(|(&l, &r)| {
            let (lf, rf) = (finite_f64(l), finite_f64(r));
            lf * lf + rf * rf
        })
        .sum()
}

fn stereo_rms_range(left: &[f32], right: &[f32], start: usize, end: usize) -> f64 {
    let count = end.saturating_sub(start);
    if count == 0 {
        return 0.0;
    }
    (stereo_sum_sq_range(left, right, start, end) / (2.0 * count as f64)).sqrt()
}

#[inline]
fn soft_limit_stereo(l: f64, r: f64, knee: f64, ceiling: f64) -> (f32, f32) {
    let peak = l.abs().max(r.abs());
    if peak <= knee || peak == 0.0 {
        (l as f32, r as f32)
    } else {
        let headroom = ceiling - knee;
        let limited = knee + headroom * ((peak - knee) / headroom).tanh();
        let scale = limited / peak;
        (
            (l * scale).clamp(-ceiling, ceiling) as f32,
            (r * scale).clamp(-ceiling, ceiling) as f32,
        )
    }
}

/// Preprocess a stereo planar voice-timbre reference using [`VoiceTimbrePrepConfig::default`].
pub fn preprocess_voice_timbre_reference(
    left: &[f32],
    right: &[f32],
    sample_rate: u32,
) -> Result<PreprocessedVoiceTimbre> {
    preprocess_voice_timbre_reference_with_config(left, right, sample_rate, &VoiceTimbrePrepConfig::default())
}

/// Preprocess a stereo planar voice-timbre reference (silence trim, cleanest 6.5–8.0 s voiced
/// window selection when longer than 8.0 s, active-voiced `-18 dBFS` RMS normalization with
/// `+24 dB` gain cap, `-3 dBFS -> -1 dBTP` smooth `tanh` peak limiter, and 15 ms cosine fades).
///
/// Strictly intended for voice-timbre cloning references (`lends_voice == true`); never invoke on
/// timeline-aligned / Exact Audio Lock / `fully_copy` / `partially_copy` tracks.
pub fn preprocess_voice_timbre_reference_with_config(
    left: &[f32],
    right: &[f32],
    sample_rate: u32,
    config: &VoiceTimbrePrepConfig,
) -> Result<PreprocessedVoiceTimbre> {
    config.validate()?;
    let n = left.len().min(right.len());
    if sample_rate == 0 || n == 0 {
        return Err(MediaError::Config(
            "preprocess_voice_timbre_reference requires non-empty stereo PCM and sample_rate > 0".into(),
        ));
    }

    let sr = f64::from(sample_rate);
    let frame_samples = (sr * config.frame_ms / 1000.0).round().max(1.0) as usize;
    let margin_samples = (sr * config.trim_margin_ms / 1000.0).round() as usize;
    let max_samples = (sr * config.max_duration_s).round().max(1.0) as usize;
    let min_samples = ((sr * config.min_window_s).round().max(1.0) as usize).min(max_samples);
    let trim_thresh = db_to_lin(config.trim_threshold_db);
    let voiced_thresh = db_to_lin(config.voiced_threshold_db);
    let knee = db_to_lin(config.limiter_knee_db);
    let ceiling = db_to_lin(config.limiter_ceiling_db);

    let orig_rms_db = lin_to_db(stereo_rms_range(left, right, 0, n));

    // Step 1: Trim leading & trailing silence (< trim_threshold_db over 20 ms frames + 50 ms margin).
    let total_frames = n.div_ceil(frame_samples);
    let mut first_active: Option<usize> = None;
    let mut last_active: Option<usize> = None;
    for f in 0..total_frames {
        let s0 = f * frame_samples;
        let s1 = (s0 + frame_samples).min(n);
        if stereo_rms_range(left, right, s0, s1) >= trim_thresh {
            if first_active.is_none() {
                first_active = Some(f);
            }
            last_active = Some(f);
        }
    }

    let (win_start, win_end, was_silent) = match (first_active, last_active) {
        (None, _) | (_, None) => {
            // Entire clip is silent or below noise floor: return safely without blowing up noise.
            (0usize, n.min(max_samples), true)
        }
        (Some(first_f), Some(last_f)) => {
            let trim_start = (first_f * frame_samples).saturating_sub(margin_samples);
            let trim_end = (((last_f + 1) * frame_samples).min(n))
                .saturating_add(margin_samples)
                .min(n);
            let trimmed_len = trim_end - trim_start;

            // Step 2: If trimmed clip > max_duration_s (8.0 s), select cleanest 6.5–8.0 s window.
            if trimmed_len <= max_samples {
                (trim_start, trim_end, false)
            } else {
                let tf = trimmed_len.div_ceil(frame_samples);
                let mut t_rms = Vec::with_capacity(tf);
                let mut t_db = Vec::with_capacity(tf);
                for i in 0..tf {
                    let s0 = trim_start + i * frame_samples;
                    let s1 = (s0 + frame_samples).min(trim_end);
                    let r = stereo_rms_range(left, right, s0, s1);
                    t_rms.push(r);
                    t_db.push(lin_to_db(r).max(-120.0));
                }
                let mut is_voiced: Vec<bool> = t_rms.iter().map(|&r| r >= voiced_thresh).collect();
                if !is_voiced.iter().any(|&v| v) {
                    is_voiced = t_rms.iter().map(|&r| r >= trim_thresh).collect();
                }

                let (voiced_db_sum, voiced_db_cnt) = t_db
                    .iter()
                    .zip(&is_voiced)
                    .filter(|&(_, &v)| v)
                    .fold((0.0f64, 0usize), |(s, c), (&db, _)| (s + db, c + 1));
                let clip_voiced_mean_db = if voiced_db_cnt > 0 {
                    voiced_db_sum / (voiced_db_cnt as f64)
                } else {
                    config.voiced_threshold_db
                };

                // Boundary trough score [0, 1] at every frame cut point b in 0..=tf:
                // clipped endpoints already carry natural guard silence (1.0); interior cuts
                // score higher when adjacent frames dip well below active speech energy.
                let mut trough = vec![0.0f64; tf + 1];
                trough[0] = 1.0;
                trough[tf] = 1.0;
                for b in 1..tf {
                    let pair_db = 0.5 * (t_db[b - 1] + t_db[b]);
                    trough[b] = ((clip_voiced_mean_db - pair_db) / 15.0).clamp(0.0, 1.0);
                }

                // O(1) prefix sums for voiced count, voiced dB mean, and voiced dB variance.
                let mut pref_v = vec![0usize; tf + 1];
                let mut pref_db = vec![0.0f64; tf + 1];
                let mut pref_db2 = vec![0.0f64; tf + 1];
                for i in 0..tf {
                    let v = is_voiced[i];
                    pref_v[i + 1] = pref_v[i] + usize::from(v);
                    pref_db[i + 1] = pref_db[i] + if v { t_db[i] } else { 0.0 };
                    pref_db2[i + 1] = pref_db2[i] + if v { t_db[i] * t_db[i] } else { 0.0 };
                }

                let min_wf = (min_samples / frame_samples).max(1);
                let max_wf = max_samples.div_ceil(frame_samples).min(tf);
                let mut best_score = f64::NEG_INFINITY;
                let mut best_rel: Option<(usize, usize)> = None;

                for s in 0..tf {
                    let start_samp = s * frame_samples;
                    let e_lo = (s + min_wf).min(tf);
                    let e_hi = (s + max_wf).min(tf);
                    for e in e_lo..=e_hi {
                        let end_samp = (e * frame_samples).min(trimmed_len);
                        let samp_len = end_samp - start_samp;
                        if samp_len < min_samples || samp_len > max_samples {
                            continue;
                        }
                        let len_f = e - s;
                        let vc = pref_v[e] - pref_v[s];
                        let voiced_frac = (vc as f64) / (len_f as f64);
                        let steadiness = if vc > 1 {
                            let vcf = vc as f64;
                            let mean = (pref_db[e] - pref_db[s]) / vcf;
                            let var = ((pref_db2[e] - pref_db2[s]) / vcf - mean * mean).max(0.0);
                            1.0 / (1.0 + var.sqrt() / 10.0)
                        } else if vc == 1 {
                            1.0
                        } else {
                            0.0
                        };
                        let boundary = 0.5 * (trough[s] + trough[e]);
                        let len_bonus = if max_samples > min_samples {
                            (samp_len - min_samples) as f64 / (max_samples - min_samples) as f64
                        } else {
                            0.0
                        };
                        let score = voiced_frac + 0.20 * steadiness + 0.15 * boundary + 0.02 * len_bonus;
                        if score > best_score + 1e-12 {
                            best_score = score;
                            best_rel = Some((start_samp, end_samp));
                        }
                    }
                }

                let (rel_s, rel_e) = best_rel.unwrap_or((0, max_samples.min(trimmed_len)));
                (trim_start + rel_s, trim_start + rel_e, false)
            }
        }
    };

    let out_len = win_end - win_start;
    let out_frames = out_len.div_ceil(frame_samples);

    // Step 3: Measure active-voiced RMS on the selected window, normalize to target_rms_db
    // (capped at +max_gain_db), apply smooth tanh peak limiter, and apply 15 ms cosine fades.
    let mut win_frame_rms = Vec::with_capacity(out_frames);
    let mut voiced_mask = Vec::with_capacity(out_frames);
    let mut voiced_count = 0usize;
    for f in 0..out_frames {
        let s0 = win_start + f * frame_samples;
        let s1 = (s0 + frame_samples).min(win_end);
        let r = stereo_rms_range(left, right, s0, s1);
        let is_v = !was_silent && r >= voiced_thresh;
        if is_v {
            voiced_count += 1;
        }
        win_frame_rms.push(r);
        voiced_mask.push(is_v);
    }
    let voiced_fraction = if out_frames > 0 {
        (voiced_count as f64) / (out_frames as f64)
    } else {
        0.0
    };

    let active_mask: Vec<bool> = if was_silent {
        vec![false; out_frames]
    } else if voiced_count > 0 {
        voiced_mask
    } else if win_frame_rms.iter().any(|&r| r >= trim_thresh) {
        win_frame_rms.iter().map(|&r| r >= trim_thresh).collect()
    } else {
        vec![true; out_frames]
    };

    let (input_voiced_rms_db, applied_gain_db) = if was_silent {
        let r = stereo_rms_range(left, right, win_start, win_end);
        (lin_to_db(r), 0.0)
    } else {
        let mut active_ss = 0.0f64;
        let mut active_n = 0usize;
        for (f, &active) in active_mask.iter().enumerate() {
            if active {
                let s0 = win_start + f * frame_samples;
                let s1 = (s0 + frame_samples).min(win_end);
                active_ss += stereo_sum_sq_range(left, right, s0, s1);
                active_n += s1 - s0;
            }
        }
        let r = if active_n > 0 {
            (active_ss / (2.0 * active_n as f64)).sqrt()
        } else {
            0.0
        };
        let db = lin_to_db(r);
        let gain_db = if r > 1e-6 {
            (config.target_rms_db - db).min(config.max_gain_db)
        } else {
            0.0
        };
        (db, gain_db)
    };
    let gain = db_to_lin(applied_gain_db);

    let mut out_l = Vec::with_capacity(out_len);
    let mut out_r = Vec::with_capacity(out_len);
    for i in win_start..win_end {
        let (sl, sr_v) = soft_limit_stereo(
            finite_f64(left[i]) * gain,
            finite_f64(right[i]) * gain,
            knee,
            ceiling,
        );
        out_l.push(sl);
        out_r.push(sr_v);
    }

    let fade_samples = ((sr * config.fade_ms / 1000.0).round() as usize).min(out_len / 2);
    for i in 0..fade_samples {
        let w = (0.5 * (1.0 - (PI * (i as f64) / (fade_samples as f64)).cos())) as f32;
        out_l[i] *= w;
        out_r[i] *= w;
        let tail = out_len - 1 - i;
        out_l[tail] *= w;
        out_r[tail] *= w;
    }

    let out_rms_db = lin_to_db(stereo_rms_range(&out_l, &out_r, 0, out_len));
    let out_voiced_rms_db = if was_silent {
        out_rms_db
    } else {
        let mut active_ss = 0.0f64;
        let mut active_n = 0usize;
        for (f, &active) in active_mask.iter().enumerate() {
            if active {
                let s0 = f * frame_samples;
                let s1 = (s0 + frame_samples).min(out_len);
                active_ss += stereo_sum_sq_range(&out_l, &out_r, s0, s1);
                active_n += s1 - s0;
            }
        }
        if active_n > 0 {
            lin_to_db((active_ss / (2.0 * active_n as f64)).sqrt())
        } else {
            out_rms_db
        }
    };
    let out_peak = out_l
        .iter()
        .chain(&out_r)
        .fold(0.0f32, |m, &v| m.max(v.abs()));

    Ok(PreprocessedVoiceTimbre {
        left: out_l,
        right: out_r,
        stats: VoiceTimbrePrepStats {
            orig_samples: n,
            out_samples: out_len,
            sample_rate,
            window_start_sample: win_start,
            window_end_sample: win_end,
            orig_rms_db,
            input_voiced_rms_db,
            out_rms_db,
            out_voiced_rms_db,
            applied_gain_db,
            out_peak,
            voiced_fraction,
            was_silent,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bessel_kaiser_fft_stft_mel_and_resample_parity() {
        assert!((bessel_i0(0.0) - 1.0).abs() < 1e-14 && (bessel_i0(1.0) - 1.266_065_877_752_008_4).abs() < 1e-14 && (bessel_i0(5.0) - 27.239_871_823_604_442).abs() < 1e-13 && (bessel_i0(10.0) - 2_815.716_628_466_254_4).abs() < 1e-11);
        let f = kaiser_sinc_filter1d(0.25, 0.3, 12).unwrap();
        let exp_k = [0.002_029_0f32, 0.009_389_5, -0.025_543_5, -0.057_657_4, 0.128_572_6, 0.443_209_8, 0.443_209_8, 0.128_572_6, -0.057_657_4, -0.025_543_5, 0.009_389_5, 0.002_029_0];
        assert!(f.iter().zip(exp_k.iter()).all(|(g, e)| (g - e).abs() < 1e-6) && kaiser_sinc_filter1d(0.25, 0.3, 0).is_err() && (hann_window_periodic(4)[2] - 1.0).abs() < 1e-6);
        let (n, mut im) = (64usize, vec![0.0f32; 64]);
        let mut re: Vec<f32> = (0..n).map(|i| (2.0 * PI * 5.0 * i as f64 / n as f64).cos() as f32).collect();
        fft_radix2_in_place(&mut re, &mut im);
        assert!((re[5] - 32.0).abs() < 1e-4 && (re[n - 5] - 32.0).abs() < 1e-4 && re[0].abs() < 1e-4);
        let x: Vec<f32> = (0..1600).map(|i| (2.0 * PI * 440.0 * i as f64 / 16_000.0).sin() as f32).collect();
        let (spec, nf, nt) = stft_magnitude(&x, 1024, 1024, 160, true, StftPadMode::Reflect, 1.0).unwrap();
        assert_eq!((nf, nt), (513, 11));
        for (off, &exp) in [4.957_85f32, 97.922_43, 251.801_45, 158.744_08, 8.943_53].iter().enumerate() { assert!((spec[(26 + off) * nt + 5] - exp).abs() < 1e-3); }
        let fb = slaney_mel_filterbank(16_000, 1024, 64, 0.0, 8000.0).unwrap();
        let peaks: Vec<usize> = (0..64).map(|m| fb[m * 513..(m + 1) * 513].iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0).collect();
        assert!(peaks.windows(2).all(|w| w[1] >= w[0]));
        let (mel, shape) = waveform_to_log_mel_f32(&[0.0f32; 16_000], 1, 16_000, &LogMelConfig::ltx25_16k()).unwrap();
        assert!(shape == [1, 2, 101, 64] && mel.iter().all(|&v| (v - 1e-5_f32.ln()).abs() < 1e-5));
        let x48: Vec<f32> = (0..4800).map(|i| (0.3 + 0.5 * (2.0 * PI * 440.0 * i as f64 / 48_000.0).sin()) as f32).collect();
        for win in [ResampleWindow::Hann, ResampleWindow::Kaiser { beta: KAISER_DEFAULT_BETA }, ResampleWindow::Linear] {
            let (y, n_out) = resample_waveform(&x48, 1, 48_000, 16_000, win).unwrap();
            assert!(n_out == 1600 && y[64..1536].iter().enumerate().all(|(k, &v)| (v - (0.3 + 0.5 * (2.0 * PI * 440.0 * (k + 64) as f64 / 16_000.0).sin()) as f32).abs() < 1e-2));
        }
    }

    fn synth_tone_segment(sr: u32, start_s: f64, end_s: f64, rms_db: f64, freq_hz: f64, buf: &mut [f32]) {
        // Peak amplitude of a sine wave for target RMS is `rms * sqrt(2)`.
        let amp = db_to_lin(rms_db) * 2.0_f64.sqrt();
        let i0 = (start_s * f64::from(sr)).round() as usize;
        let i1 = ((end_s * f64::from(sr)).round() as usize).min(buf.len());
        for (idx, slot) in buf[i0..i1].iter_mut().enumerate() {
            let t = (i0 + idx) as f64 / f64::from(sr);
            *slot = (amp * (2.0 * PI * freq_hz * t).sin()) as f32;
        }
    }

    #[test]
    fn voice_timbre_prep_trims_selects_clean_window_and_normalizes_14_3s_quiet_clip() {
        let sr = 32_000u32;
        let total_samples = (14.3 * f64::from(sr)).round() as usize;
        let mut left = vec![0.0f32; total_samples];
        // Emulate spk_4507: 0.6 s dead leading silence, choppy early phrases, a clean 7.2 s voiced
        // span [2.6 s, 9.8 s] bounded by pauses, trailing speech with gaps, and 0.5 s trailing silence.
        synth_tone_segment(sr, 0.6, 1.3, -30.0, 220.0, &mut left);
        synth_tone_segment(sr, 1.7, 2.2, -30.0, 220.0, &mut left);
        synth_tone_segment(sr, 2.6, 9.8, -30.0, 260.0, &mut left);
        synth_tone_segment(sr, 10.4, 12.1, -30.0, 240.0, &mut left);
        synth_tone_segment(sr, 12.6, 13.8, -30.0, 240.0, &mut left);
        // Inject a sharp transient spike inside the clean span to exercise the -1 dBTP soft limiter.
        let spike_i = (5.0 * f64::from(sr)) as usize;
        left[spike_i] = 0.45;
        let right = left.clone();

        let out = preprocess_voice_timbre_reference(&left, &right, sr).unwrap();
        let s = out.stats;
        let out_dur = s.out_samples as f64 / f64::from(sr);
        let win_start_s = s.window_start_sample as f64 / f64::from(sr);
        let win_end_s = s.window_end_sample as f64 / f64::from(sr);

        assert!(!s.was_silent);
        assert_eq!(out.left.len(), out.right.len());
        assert_eq!(out.left.len(), s.out_samples);
        assert!(
            (6.5..=8.0).contains(&out_dur),
            "expected 6.5–8.0 s selected window, got {out_dur:.3} s ([{win_start_s:.2}, {win_end_s:.2}])"
        );
        // Selected window must snap cleanly around the 7.2 s pause-bounded span [2.6, 9.8].
        assert!(
            (2.50..=2.66).contains(&win_start_s) && (9.74..=9.90).contains(&win_end_s),
            "expected window near [2.6, 9.8], got [{win_start_s:.3}, {win_end_s:.3}]"
        );
        assert!(s.voiced_fraction >= 0.95, "expected clean voiced window, got {:.3}", s.voiced_fraction);
        assert!(
            (s.out_voiced_rms_db - (-18.0)).abs() <= 0.5,
            "expected out_voiced_rms_db within +-0.5 dB of -18 dBFS, got {:.2} dB",
            s.out_voiced_rms_db
        );
        assert!(
            (s.out_rms_db - (-18.0)).abs() <= 0.5,
            "expected out_rms_db within +-0.5 dB of -18 dBFS, got {:.2} dB",
            s.out_rms_db
        );
        assert!(
            s.out_peak <= 0.892,
            "soft limiter must clamp transient peaks <= 0.892 (-1 dBTP), got {}",
            s.out_peak
        );
        // 15 ms cosine fade-in/out must start and end cleanly at zero.
        assert_eq!(out.left[0], 0.0);
        assert_eq!(out.right[0], 0.0);
        assert_eq!(*out.left.last().unwrap(), 0.0);
        assert_eq!(*out.right.last().unwrap(), 0.0);
        // Deterministic repeat must be bit-identical.
        let out2 = preprocess_voice_timbre_reference(&left, &right, sr).unwrap();
        assert_eq!(out, out2);
    }

    #[test]
    fn voice_timbre_prep_preserves_short_trimmed_clip_and_handles_silence_and_gain_cap() {
        let sr = 32_000u32;
        // 1. Clip <= 8.0 s after trimming keeps full trimmed span (no slicing).
        let mut short = vec![0.0f32; 7 * sr as usize];
        synth_tone_segment(sr, 0.8, 5.8, -26.0, 300.0, &mut short);
        let res = preprocess_voice_timbre_reference(&short, &short, sr).unwrap();
        let dur = res.stats.out_samples as f64 / f64::from(sr);
        assert!(
            (5.05..=5.15).contains(&dur),
            "5.0 s speech + 2x50 ms margin should stay ~5.1 s, got {dur:.3} s"
        );
        assert!((res.stats.out_voiced_rms_db - (-18.0)).abs() <= 0.3);

        // 2. Pure digital silence and -60 dBFS noise floor never panic or amplify noise.
        let zeros = vec![0.0f32; 10 * sr as usize];
        let z_out = preprocess_voice_timbre_reference(&zeros, &zeros, sr).unwrap();
        assert!(z_out.stats.was_silent);
        assert_eq!(z_out.stats.applied_gain_db, 0.0);
        assert_eq!(z_out.stats.out_peak, 0.0);
        assert_eq!(z_out.stats.out_samples, 8 * sr as usize);

        let mut noise = vec![0.0f32; 10 * sr as usize];
        synth_tone_segment(sr, 0.0, 10.0, -58.0, 180.0, &mut noise);
        let n_out = preprocess_voice_timbre_reference(&noise, &noise, sr).unwrap();
        assert!(n_out.stats.was_silent);
        assert_eq!(n_out.stats.applied_gain_db, 0.0);
        assert!(n_out.stats.out_peak < 0.01);

        // 3. Explicit custom low threshold proves +24 dB max gain cap is strictly enforced.
        let mut ultra_quiet = vec![0.0f32; 4 * sr as usize];
        synth_tone_segment(sr, 0.5, 3.5, -50.0, 250.0, &mut ultra_quiet);
        let cfg = VoiceTimbrePrepConfig {
            trim_threshold_db: -60.0,
            voiced_threshold_db: -55.0,
            ..Default::default()
        };
        let q_out = preprocess_voice_timbre_reference_with_config(&ultra_quiet, &ultra_quiet, sr, &cfg).unwrap();
        assert!(!q_out.stats.was_silent);
        assert!((q_out.stats.applied_gain_db - 24.0).abs() < 1e-6);
        assert!((q_out.stats.out_voiced_rms_db - (-26.0)).abs() <= 0.5);

        // 4. Hot clip (-8 dBFS with >1.0 peaks) attenuates cleanly and never clips.
        let mut hot = vec![0.0f32; 3 * sr as usize];
        synth_tone_segment(sr, 0.2, 2.8, -8.0, 320.0, &mut hot);
        let h_out = preprocess_voice_timbre_reference(&hot, &hot, sr).unwrap();
        assert!(h_out.stats.applied_gain_db < -9.0);
        assert!((h_out.stats.out_voiced_rms_db - (-18.0)).abs() <= 0.3);
        assert!(h_out.stats.out_peak <= 0.892);

        // 5. Empty input & sample_rate == 0 fail loudly.
        assert!(preprocess_voice_timbre_reference(&[], &[], sr).is_err());
        assert!(preprocess_voice_timbre_reference(&[0.1], &[0.1], 0).is_err());

        // 6. Non-finite samples (NaN / Inf) are sanitized cleanly; arbitrary sample rates (48 kHz) work.
        let sr48 = 48_000u32;
        let mut dirty = vec![0.0f32; 4 * sr48 as usize];
        synth_tone_segment(sr48, 0.5, 3.5, -28.0, 240.0, &mut dirty);
        dirty[sr48 as usize] = f32::NAN;
        dirty[sr48 as usize + 1] = f32::INFINITY;
        let clean = preprocess_voice_timbre_reference(&dirty, &dirty, sr48).unwrap();
        assert!(clean.left.iter().chain(&clean.right).all(|v| v.is_finite()));
        assert!((clean.stats.out_voiced_rms_db - (-18.0)).abs() <= 0.3);
        assert!(clean.stats.out_peak <= 0.892);
    }

    #[test]
    fn voice_timbre_prep_prefers_steady_voiced_span_and_preserves_stereo_balance() {
        let sr = 32_000u32;
        let total = 15 * sr as usize;
        let mut left = vec![0.0f32; total];
        // First half [0.4, 7.4]: erratic alternating loud/quiet speech (-16 dBFS / -34 dBFS).
        for sec in 0..7 {
            let db = if sec % 2 == 0 { -16.0 } else { -34.0 };
            synth_tone_segment(sr, 0.4 + f64::from(sec), 1.4 + f64::from(sec), db, 220.0, &mut left);
        }
        // Pause [7.4, 7.8] followed by steady clean speech [7.8, 14.8] at -28 dBFS.
        synth_tone_segment(sr, 7.8, 14.8, -28.0, 260.0, &mut left);
        // Asymmetric stereo panning (L = 1.0x, R = 0.5x) + transient to verify stereo-linked limiter.
        let mut right: Vec<f32> = left.iter().map(|&v| v * 0.5).collect();
        let spike_i = (10.0 * f64::from(sr)) as usize;
        left[spike_i] = 0.8;
        right[spike_i] = 0.4;

        let out = preprocess_voice_timbre_reference(&left, &right, sr).unwrap();
        let win_start_s = out.stats.window_start_sample as f64 / f64::from(sr);
        let win_end_s = out.stats.window_end_sample as f64 / f64::from(sr);
        assert!(
            win_start_s >= 7.5 && win_end_s <= 14.9,
            "expected steadier second span [7.8, 14.8], got [{win_start_s:.2}, {win_end_s:.2}]"
        );
        assert!(out.stats.out_peak <= 0.892);
        // Stereo-linked limiter preserves exact 2:1 L/R ratio even on the heavily limited spike.
        let rel_spike = spike_i - out.stats.window_start_sample;
        let ratio = out.left[rel_spike] / out.right[rel_spike];
        assert!((ratio - 2.0).abs() < 1e-4, "expected preserved 2.0 L/R ratio on spike, got {ratio}");
    }
}
