//! Pure-Rust audio DSP & decoding shared across `minimax-h3`, `ltx-2.5`, and `kandinsky-6`.

use std::f64::consts::PI;
use std::path::Path;
use serde::{Deserialize, Serialize};
use crate::mux::{DecodedAudioStereoF32, try_decode_wav_stereo_f32};
use crate::{MediaError, Result};

pub const DEFAULT_RESAMPLE_LOWPASS_FILTER_WIDTH: usize = 6;
pub const DEFAULT_RESAMPLE_ROLLOFF: f64 = 0.99;
pub const KAISER_DEFAULT_BETA: f64 = 14.769_656_459_379_492;
#[cfg(feature = "ffmpeg")]
const MAX_DECODED_AUDIO_PCM_BYTES: u64 = 1024 * 1024 * 1024;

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

#[derive(Debug, Clone, Copy)]
pub enum AudioInput<'a> { Path(&'a Path), Bytes(&'a [u8]) }
impl<'a> From<&'a Path> for AudioInput<'a> { fn from(p: &'a Path) -> Self { Self::Path(p) } }
impl<'a> From<&'a [u8]> for AudioInput<'a> { fn from(b: &'a [u8]) -> Self { Self::Bytes(b) } }

/// Extract sample rate (Hz) from an uncompressed RIFF/WAVE header.
pub fn parse_wav_sample_rate(bytes: &[u8]) -> Option<u32> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" { return None; }
    let mut pos = 12usize;
    while pos + 8 <= bytes.len() {
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().ok()?) as usize;
        let end = pos.checked_add(8)?.checked_add(size)?;
        if end > bytes.len() { return None; }
        if &bytes[pos..pos + 4] == b"fmt " && size >= 16 { return Some(u32::from_le_bytes(bytes[pos + 12..pos + 16].try_into().ok()?)); }
        pos = end.checked_add(size & 1)?;
    }
    None
}

/// Decode stereo F32 PCM from path or bytes at `target_sample_rate` Hz (`0` keeps native WAV rate).
pub fn decode_audio_stereo_f32<'a>(input: impl Into<AudioInput<'a>>, target_sample_rate: u32) -> Result<DecodedAudioStereoF32> {
    let source = input.into();
    let owned;
    let raw: &[u8] = match source {
        AudioInput::Bytes(b) => b,
        AudioInput::Path(p) => {
            #[cfg(feature = "ffmpeg")] { crate::mux::validate_local_path_no_nul(p)?; crate::mux::reject_if_symlink(p)?; }
            owned = std::fs::read(p)?; &owned
        }
    };
    if let (Some(sr), Some((left, right))) = (parse_wav_sample_rate(raw), try_decode_wav_stereo_f32(raw)) && sr > 0 {
        if target_sample_rate == 0 || sr == target_sample_rate { return Ok(DecodedAudioStereoF32 { sample_rate: sr, left, right }); }
        let (left, right) = resample_stereo_planar(&left, &right, sr, target_sample_rate)?;
        return Ok(DecodedAudioStereoF32 { sample_rate: target_sample_rate, left, right });
    }
    #[cfg(feature = "ffmpeg")] {
        use std::io::Write as _;
        if target_sample_rate == 0 { return Err(MediaError::Config("non-WAV audio requires target_sample_rate > 0".into())); }
        let (_guard, path_buf);
        let path: &Path = match source {
            AudioInput::Path(p) => p,
            AudioInput::Bytes(bytes) => {
                _guard = crate::mux::TempDirGuard::create_private(&std::env::temp_dir(), "aud")?;
                path_buf = _guard.path().join("input.bin");
                crate::mux::create_new_file_no_follow(&path_buf)?.write_all(bytes)?; &path_buf
            }
        };
        let mut cmd = std::process::Command::new("ffmpeg");
        cmd.args(["-loglevel", "error", "-nostdin"]).args(crate::mux::ffmpeg_input_args(path, true, true)?).args(["-vn", "-ar", &target_sample_rate.to_string(), "-ac", "2", "-f", "f32le", "pipe:1"]);
        let pcm = crate::mux::run_ffmpeg_stdout_bounded(cmd, MAX_DECODED_AUDIO_PCM_BYTES, "ffmpeg audio decode")?;
        let (mut left, mut right) = (Vec::with_capacity(pcm.len() / 8), Vec::with_capacity(pcm.len() / 8));
        for ch in pcm.as_chunks::<8>().0 { left.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]])); right.push(f32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]])); }
        Ok(DecodedAudioStereoF32 { sample_rate: target_sample_rate, left, right })
    }
    #[cfg(not(feature = "ffmpeg"))] Err(MediaError::Codec("non-WAV audio requires feature = \"ffmpeg\"".into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bessel_kaiser_fft_stft_mel_resample_and_decode_parity() {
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
        let mut wav = b"RIFF\x24\x05\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x02\x00\x80\x3e\x00\x00\x00\xfa\x00\x00\x04\x00\x10\x00data\x00\x05\x00\x00".to_vec();
        for _ in 0..320 { wav.extend_from_slice(&16384i16.to_le_bytes()); wav.extend_from_slice(&(-16384i16).to_le_bytes()); }
        let dec = decode_audio_stereo_f32(wav.as_slice(), 16_000).unwrap();
        assert!((dec.left[0] - 0.5).abs() < 1e-4 && (dec.right[0] + 0.5).abs() < 1e-4 && decode_audio_stereo_f32(wav.as_slice(), 8_000).unwrap().left.len() == 160);
    }
}
