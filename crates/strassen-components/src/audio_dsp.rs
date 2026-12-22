//! Canonical pure-Rust audio DSP utilities (`#![forbid(unsafe_code)]`, `cr-436` Phase 3):
//! complex STFT / overlap-add ISTFT, Slaney & HTK Mel filterbanks, log-mel spectrograms,
//! windowed-sinc resampling, and peak / ITU-R BS.1770-4 LUFS loudness normalization.

#![forbid(unsafe_code)]

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};
pub use strassen_media::audio::{
    DEFAULT_RESAMPLE_LOWPASS_FILTER_WIDTH, DEFAULT_RESAMPLE_ROLLOFF, KAISER_DEFAULT_BETA,
    LogMelConfig, ResampleWindow, StftPadMode, bessel_i0, fft_radix2_in_place,
    fft_radix2_in_place_f64, hann_window_periodic, kaiser_sinc_filter1d, resample_waveform,
    resample_waveform_with_params, stft_magnitude, waveform_to_log_mel_f32,
};

use crate::{Error, Result};

/// Mel frequency scale (`Slaney` for LTX-2.5 / librosa / torchaudio; `Htk` for classic ASR).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MelScale { #[default] Slaney, Htk }

/// Triangular mel filter normalization mode (`Slaney` area-normalized vs unit-peak `None`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MelNorm { #[default] Slaney, None }

/// Complex STFT spectrum in row-major `[n_freqs, n_frames]` layout (`n_freqs = n_fft / 2 + 1`).
#[derive(Debug, Clone, PartialEq)]
pub struct StftOutput { pub real: Vec<f32>, pub imag: Vec<f32>, pub n_freqs: usize, pub n_frames: usize }

impl StftOutput {
    /// Magnitude (or power) spectrum `[n_freqs, n_frames]`: `(re^2 + im^2)^(power / 2)`.
    pub fn magnitude(&self, power: f32) -> Result<Vec<f32>> {
        if !power.is_finite() || power <= 0.0 || self.real.len() != self.imag.len() {
            return Err(Error::Config("invalid StftOutput::magnitude parameters".into()));
        }
        let p64 = f64::from(power);
        Ok(self.real.iter().zip(&self.imag).map(|(&r, &i)| {
            let msq = f64::from(r) * f64::from(r) + f64::from(i) * f64::from(i);
            (if (p64 - 1.0).abs() < 1e-12 { msq.sqrt() } else if (p64 - 2.0).abs() < 1e-12 { msq } else { msq.powf(0.5 * p64) }) as f32
        }).collect())
    }
}

fn center_hann_window(n_fft: usize, win_length: usize) -> Vec<f64> {
    let (mut win, off) = (vec![0.0f64; n_fft], (n_fft - win_length) / 2);
    for (i, &w) in hann_window_periodic(win_length).iter().enumerate() { win[off + i] = f64::from(w); }
    win
}

fn dft_or_fft(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    if n.is_power_of_two() {
        if inverse { for v in im.iter_mut() { *v = -*v; } }
        fft_radix2_in_place_f64(re, im);
        if inverse { let inv = 1.0 / (n as f64); for (r, i) in re.iter_mut().zip(im.iter_mut()) { (*r, *i) = (*r * inv, -*i * inv); } }
    } else {
        let (step, scale, sr, si) = ((if inverse { 2.0 } else { -2.0 }) * PI / (n as f64), if inverse { 1.0 / (n as f64) } else { 1.0 }, re.to_vec(), im.to_vec());
        for k in 0..n {
            let (ar, ai) = (0..n).fold((0.0, 0.0), |(ar, ai), t| { let (s, c) = (step * (k as f64) * (t as f64)).sin_cos(); (ar + sr[t] * c - si[t] * s, ai + sr[t] * s + si[t] * c) });
            (re[k], im[k]) = (ar * scale, ai * scale);
        }
    }
}

/// Complex STFT matching `torch.stft(..., return_complex=True)` with periodic Hann window.
pub fn stft_complex(signal: &[f32], n_fft: usize, win_length: usize, hop_length: usize, center: bool, pad_mode: StftPadMode) -> Result<StftOutput> {
    if n_fft < 2 || win_length == 0 || win_length > n_fft || hop_length == 0 || signal.is_empty() { return Err(Error::Config("invalid stft_complex parameters".into())); }
    let padded: Vec<f64> = if center {
        let (pad, len) = (n_fft / 2, signal.len());
        if pad_mode == StftPadMode::Reflect && len <= pad { return Err(Error::Config("stft_complex signal too short for reflect pad".into())); }
        (0..len + 2 * pad).map(|i| {
            let s = i as isize - pad as isize;
            if s >= 0 && (s as usize) < len { f64::from(signal[s as usize]) } else { match pad_mode {
                StftPadMode::Zero => 0.0,
                StftPadMode::Replicate => f64::from(signal[s.clamp(0, (len - 1) as isize) as usize]),
                StftPadMode::Reflect => f64::from(signal[(if s < 0 { -s } else { 2 * (len as isize - 1) - s }) as usize]),
            }}
        }).collect()
    } else if signal.len() < n_fft { return Err(Error::Config("stft_complex center=false requires signal.len() >= n_fft".into())); }
    else { signal.iter().map(|&v| f64::from(v)).collect() };
    let (n_frames, n_freqs, win) = ((padded.len() - n_fft) / hop_length + 1, n_fft / 2 + 1, center_hann_window(n_fft, win_length));
    let (mut real, mut imag, mut re, mut im) = (vec![0.0f32; n_freqs * n_frames], vec![0.0f32; n_freqs * n_frames], vec![0.0f64; n_fft], vec![0.0f64; n_fft]);
    for fi in 0..n_frames {
        for k in 0..n_fft { (re[k], im[k]) = (padded[fi * hop_length + k] * win[k], 0.0); }
        dft_or_fft(&mut re, &mut im, false);
        for f in 0..n_freqs { (real[f * n_frames + fi], imag[f * n_frames + fi]) = (re[f] as f32, im[f] as f32); }
    }
    Ok(StftOutput { real, imag, n_freqs, n_frames })
}

/// Overlap-add inverse STFT matching `torch.istft` with Hann synthesis window & NOLA normalization.
pub fn istft(stft: &StftOutput, n_fft: usize, win_length: usize, hop_length: usize, center: bool, target_len: Option<usize>) -> Result<Vec<f32>> {
    let (n_freqs, expected) = (n_fft / 2 + 1, (n_fft / 2 + 1).checked_mul(stft.n_frames).unwrap_or(0));
    if n_fft < 2 || win_length == 0 || win_length > n_fft || hop_length == 0 || stft.n_freqs != n_freqs || stft.n_frames == 0 || stft.real.len() != expected || stft.imag.len() != expected {
        return Err(Error::Config("invalid istft parameters or spectrum shape".into()));
    }
    let (raw_len, win) = (n_fft + (stft.n_frames - 1) * hop_length, center_hann_window(n_fft, win_length));
    let (mut acc, mut win_sq, mut re, mut im) = (vec![0.0f64; raw_len], vec![0.0f64; raw_len], vec![0.0f64; n_fft], vec![0.0f64; n_fft]);
    for fi in 0..stft.n_frames {
        for f in 0..n_freqs { (re[f], im[f]) = (f64::from(stft.real[f * stft.n_frames + fi]), f64::from(stft.imag[f * stft.n_frames + fi])); }
        for k in n_freqs..n_fft { let m = n_fft - k; (re[k], im[k]) = (re[m], -im[m]); }
        dft_or_fft(&mut re, &mut im, true);
        for n in 0..n_fft { acc[fi * hop_length + n] += re[n] * win[n]; win_sq[fi * hop_length + n] += win[n] * win[n]; }
    }
    let pad = if center { n_fft / 2 } else { 0 };
    if raw_len < 2 * pad {
        return Err(Error::Config("istft output shorter than center padding".into()));
    }
    let (start, end, extra_zeros) = match target_len {
        Some(len) => {
            let avail = raw_len - pad;
            let take = len.min(avail);
            (pad, pad + take, len - take)
        }
        None => (pad, raw_len - pad, 0),
    };
    let mut out = Vec::with_capacity((end - start) + extra_zeros);
    for i in start..end {
        if win_sq[i] <= 1e-11 {
            return Err(Error::Config(format!(
                "istft NOLA condition violated at sample {} (window_sum_sq={})",
                i - start,
                win_sq[i]
            )));
        }
        out.push((acc[i] / win_sq[i]) as f32);
    }
    if extra_zeros > 0 {
        out.resize(out.len() + extra_zeros, 0.0);
    }
    Ok(out)
}

/// Convert Hz to Mel frequency on the requested [`MelScale`].
pub fn hz_to_mel(freq_hz: f64, scale: MelScale) -> f64 {
    match scale { MelScale::Slaney => if freq_hz >= 1000.0 { 15.0 + (freq_hz / 1000.0).ln() / (6.4f64.ln() / 27.0) } else { freq_hz * 0.015 }, MelScale::Htk => 2595.0 * (1.0 + freq_hz / 700.0).log10() }
}
/// Convert Mel frequency back to Hz on the requested [`MelScale`].
pub fn mel_to_hz(mel: f64, scale: MelScale) -> f64 {
    match scale { MelScale::Slaney => if mel >= 15.0 { 1000.0 * ((6.4f64.ln() / 27.0) * (mel - 15.0)).exp() } else { mel * (200.0 / 3.0) }, MelScale::Htk => 700.0 * (10.0f64.powf(mel / 2595.0) - 1.0) }
}
/// Triangular mel filterbank `[n_mels, n_fft / 2 + 1]` supporting Slaney and HTK scales.
pub fn mel_filterbank(sample_rate: u32, n_fft: usize, n_mels: usize, f_min: f64, f_max: f64, scale: MelScale, norm: MelNorm) -> Result<Vec<f32>> {
    let nyq = f64::from(sample_rate) / 2.0;
    if sample_rate == 0 || n_fft < 2 || n_mels == 0 || !f_min.is_finite() || !f_max.is_finite() || f_min < 0.0 || f_max <= f_min || f_max > nyq + 1e-6 { return Err(Error::Config("invalid mel_filterbank parameters".into())); }
    let (n_freqs, m0, m1) = (n_fft / 2 + 1, hz_to_mel(f_min, scale), hz_to_mel(f_max, scale));
    let f_pts: Vec<f64> = (0..n_mels + 2).map(|i| mel_to_hz(m0 + (i as f64) / ((n_mels + 1) as f64) * (m1 - m0), scale)).collect();
    let freqs: Vec<f64> = (0..n_freqs).map(|k| nyq * (k as f64) / ((n_freqs - 1) as f64)).collect();
    let mut fb = vec![0.0f32; n_mels * n_freqs];
    for m in 0..n_mels {
        let ((fl, fc, fr), enorm) = ((f_pts[m], f_pts[m + 1], f_pts[m + 2]), match norm { MelNorm::Slaney => 2.0 / (f_pts[m + 2] - f_pts[m]), MelNorm::None => 1.0 });
        let (dn, up) = (fc - fl, fr - fc);
        for (k, &f) in freqs.iter().enumerate() { fb[m * n_freqs + k] = ((if dn > 0.0 { (f - fl) / dn } else { 0.0 }).min(if up > 0.0 { (fr - f) / up } else { 0.0 }).max(0.0) * enorm) as f32; }
    }
    Ok(fb)
}
/// Slaney-scale, Slaney-area-normalized mel filterbank `[n_mels, n_fft / 2 + 1]`.
pub fn slaney_mel_filterbank(sr: u32, n_fft: usize, n_mels: usize, f_min: f64, f_max: f64) -> Result<Vec<f32>> { mel_filterbank(sr, n_fft, n_mels, f_min, f_max, MelScale::Slaney, MelNorm::Slaney) }
/// HTK-scale unnormalized mel filterbank `[n_mels, n_fft / 2 + 1]`.
pub fn htk_mel_filterbank(sr: u32, n_fft: usize, n_mels: usize, f_min: f64, f_max: f64) -> Result<Vec<f32>> { mel_filterbank(sr, n_fft, n_mels, f_min, f_max, MelScale::Htk, MelNorm::None) }

/// Convert channel-major PCM `[in_channels, in_samples]` into `[1, cfg.channels, n_frames, n_mels]` log-mel spectrogram.
pub fn log_mel_spectrogram(waveform: &[f32], in_channels: usize, in_sample_rate: u32, cfg: &LogMelConfig, scale: MelScale, norm: MelNorm) -> Result<(Vec<f32>, [usize; 4])> {
    cfg.validate().map_err(|e| Error::Config(e.to_string()))?;
    if in_channels == 0 || in_sample_rate == 0 || waveform.is_empty() || !waveform.len().is_multiple_of(in_channels) { return Err(Error::Config("invalid log_mel_spectrogram input".into())); }
    let (resampled, res_len) = resample_waveform_with_params(waveform, in_channels, in_sample_rate, cfg.sample_rate, cfg.resample_window, cfg.resample_lowpass_filter_width, cfg.resample_rolloff).map_err(|e| Error::Config(e.to_string()))?;
    let fb = mel_filterbank(cfg.sample_rate, cfg.n_fft, cfg.n_mels, cfg.f_min, cfg.f_max, scale, norm)?;
    let unique = if in_channels < cfg.channels { if in_channels != 1 { return Err(Error::Config("only mono expands to multi-channel mel".into())); } 1 } else { cfg.channels };
    let (mut ch_mels, mut n_frames) = (Vec::with_capacity(unique), 0usize);
    for c in 0..unique {
        let (mag, n_freqs, nf) = stft_magnitude(&resampled[c * res_len..(c + 1) * res_len], cfg.n_fft, cfg.win_length, cfg.hop_length, cfg.center, cfg.pad_mode, cfg.power).map_err(|e| Error::Config(e.to_string()))?;
        n_frames = nf;
        let mut mel_tf = vec![0.0f32; nf * cfg.n_mels];
        for t in 0..nf { for m in 0..cfg.n_mels {
            let acc: f64 = fb[m * n_freqs..(m + 1) * n_freqs].iter().enumerate().map(|(k, &w)| f64::from(w) * f64::from(mag[k * nf + t])).sum();
            mel_tf[t * cfg.n_mels + m] = acc.max(f64::from(cfg.log_clamp_min)).ln() as f32;
        }}
        ch_mels.push(mel_tf);
    }
    let mut out = Vec::with_capacity(cfg.channels * n_frames * cfg.n_mels);
    for c in 0..cfg.channels { out.extend_from_slice(&ch_mels[c.min(ch_mels.len() - 1)]); }
    Ok((out, [1, cfg.channels, n_frames, cfg.n_mels]))
}

/// Peak absolute sample amplitude (`0.0` on empty buffer).
pub fn peak_amplitude(samples: &[f32]) -> f32 { samples.iter().copied().fold(0.0f32, |acc, v| if v.is_finite() { acc.max(v.abs()) } else { acc }) }
/// Normalize `samples` in-place to `target_peak_db` dBFS (e.g. `-1.0`); returns applied linear gain.
pub fn normalize_peak(samples: &mut [f32], target_peak_db: f32) -> Result<f32> {
    if !target_peak_db.is_finite() || target_peak_db > 0.0 || samples.iter().any(|v| !v.is_finite()) { return Err(Error::Config("invalid normalize_peak input or target_peak_db".into())); }
    let peak = peak_amplitude(samples);
    if peak <= 1e-12 { return Ok(1.0); }
    let gain = 10.0f64.powf(f64::from(target_peak_db) / 20.0) / f64::from(peak);
    for s in samples.iter_mut() { *s = (f64::from(*s) * gain) as f32; }
    Ok(gain as f32)
}

fn k_weight_filter(samples: &[f32], sample_rate: u32) -> Vec<f64> {
    let fs = f64::from(sample_rate);
    let (k1, vh, q1) = ((PI * 1681.974_450_955_533 / fs).tan(), 10.0f64.powf(3.999_843_853_973_347 / 20.0), 0.707_175_236_955_419_6);
    let (vb, a0_1) = (vh.powf(0.499_666_774_154_541_6), 1.0 + k1 / q1 + k1 * k1);
    let s1 = [(vh + vb * k1 / q1 + k1 * k1) / a0_1, 2.0 * (k1 * k1 - vh) / a0_1, (vh - vb * k1 / q1 + k1 * k1) / a0_1, 2.0 * (k1 * k1 - 1.0) / a0_1, (1.0 - k1 / q1 + k1 * k1) / a0_1];
    let (k2, q2) = ((PI * 38.135_470_876_024_44 / fs).tan(), 0.500_327_037_323_877_3);
    let a0_2 = 1.0 + k2 / q2 + k2 * k2;
    let s2 = [1.0 / a0_2, -2.0 / a0_2, 1.0 / a0_2, 2.0 * (k2 * k2 - 1.0) / a0_2, (1.0 - k2 / q2 + k2 * k2) / a0_2];
    let run = |src: &[f64], c: [f64; 5]| -> Vec<f64> {
        let (mut z1, mut z2) = (0.0, 0.0);
        src.iter().map(|&x| { let y = c[0] * x + z1; z1 = c[1] * x - c[3] * y + z2; z2 = c[2] * x - c[4] * y; y }).collect()
    };
    let x64: Vec<f64> = samples.iter().map(|&v| f64::from(v)).collect();
    run(&run(&x64, s1), s2)
}

/// Integrated loudness (ITU-R BS.1770-4 K-weighted, gated LUFS) over planar audio channels.
pub fn integrated_lufs(planar_channels: &[&[f32]], sample_rate: u32) -> Result<f32> {
    if sample_rate == 0 || planar_channels.is_empty() || planar_channels[0].is_empty()
        || planar_channels.iter().any(|ch| ch.len() != planar_channels[0].len() || ch.iter().any(|v| !v.is_finite()))
    { return Err(Error::Config("integrated_lufs requires positive sample_rate and equal-length finite channels".into())); }
    let (len, weighted) = (planar_channels[0].len(), planar_channels.iter().map(|ch| k_weight_filter(ch, sample_rate)).collect::<Vec<_>>());
    let (win, hop) = (((f64::from(sample_rate) * 0.4).round() as usize).max(1), ((f64::from(sample_rate) * 0.1).round() as usize).max(1));
    let blocks: Vec<f64> = if len < win { vec![weighted.iter().map(|ch| ch.iter().map(|v| v * v).sum::<f64>() / (len as f64)).sum()] }
        else { (0..=len - win).step_by(hop).map(|st| weighted.iter().map(|ch| ch[st..st + win].iter().map(|v| v * v).sum::<f64>() / (win as f64)).sum()).collect() };
    let abs_kept: Vec<f64> = blocks.into_iter().filter(|&e| e > 10.0f64.powf((-70.0 + 0.691) / 10.0)).collect();
    if abs_kept.is_empty() { return Ok(f32::NEG_INFINITY); }
    let rel_thresh = (abs_kept.iter().sum::<f64>() / (abs_kept.len() as f64)) * 0.1;
    let rel_kept: Vec<f64> = abs_kept.into_iter().filter(|&e| e > rel_thresh).collect();
    if rel_kept.is_empty() { return Ok(f32::NEG_INFINITY); }
    Ok((-0.691 + 10.0 * (rel_kept.iter().sum::<f64>() / (rel_kept.len() as f64)).log10()) as f32)
}

/// Normalize planar channels in-place to `target_lufs` with optional true-peak ceiling (dBFS).
pub fn normalize_lufs(planar_channels: &mut [&mut [f32]], sample_rate: u32, target_lufs: f32, true_peak_ceiling_db: Option<f32>) -> Result<f32> {
    if !target_lufs.is_finite() { return Err(Error::Config("target_lufs must be finite".into())); }
    let refs: Vec<&[f32]> = planar_channels.iter().map(|ch| &**ch).collect();
    let measured = integrated_lufs(&refs, sample_rate)?;
    if !measured.is_finite() { return Ok(1.0); }
    let mut gain = 10.0f64.powf(f64::from(target_lufs - measured) / 20.0);
    if let Some(ceiling_db) = true_peak_ceiling_db {
        if !ceiling_db.is_finite() || ceiling_db > 0.0 { return Err(Error::Config("true_peak_ceiling_db must be finite and <= 0.0".into())); }
        let peak = planar_channels.iter().map(|ch| peak_amplitude(ch)).fold(0.0f32, f32::max);
        if peak > 1e-12 { gain = gain.min(10.0f64.powf(f64::from(ceiling_db) / 20.0) / f64::from(peak)); }
    }
    for ch in planar_channels.iter_mut() { for s in ch.iter_mut() { *s = (f64::from(*s) * gain) as f32; } }
    Ok(gain as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stft_istft_mel_scales_and_lufs_sanity() {
        let (sr, x): (u32, Vec<f32>) = (16_000, (0..1600).map(|i| (2.0 * PI * 440.0 * (i as f64) / 16_000.0).sin() as f32 * 0.5).collect());
        let stft = stft_complex(&x, 1024, 1024, 160, true, StftPadMode::Reflect).unwrap();
        let recon = istft(&stft, 1024, 1024, 160, true, Some(x.len())).unwrap();
        let err = x[160..1440].iter().zip(&recon[160..1440]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(stft.n_freqs == 513 && stft.n_frames == 11 && err < 1e-4, "STFT->ISTFT err {err}");
        let (slaney, htk) = (slaney_mel_filterbank(sr, 1024, 64, 0.0, 8000.0).unwrap(), htk_mel_filterbank(sr, 1024, 64, 0.0, 8000.0).unwrap());
        let (mel, shape) = log_mel_spectrogram(&x, 1, sr, &LogMelConfig::ltx25_16k(), MelScale::Slaney, MelNorm::Slaney).unwrap();
        assert!(slaney.len() == 64 * 513 && htk.len() == 64 * 513 && slaney != htk && shape == [1, 2, 11, 64] && mel.iter().all(|v| v.is_finite()));
        let mut l: Vec<f32> = (0..48_000).map(|i| (2.0 * PI * 1000.0 * (i as f64) / 48_000.0).sin() as f32 * 0.25).collect();
        let mut r = l.clone();
        normalize_lufs(&mut [&mut l, &mut r], 48_000, -14.0, Some(-1.0)).unwrap();
        assert!((integrated_lufs(&[&l, &r], 48_000).unwrap() - (-14.0)).abs() < 0.15);
        assert!(normalize_peak(&mut l, -1.0).unwrap() > 0.0 && (peak_amplitude(&l) - 10.0f32.powf(-1.0 / 20.0)).abs() < 1e-4);
    }

    #[test]
    fn istft_reconstructs_final_partial_hop_impulses_and_rejects_nola_violation() {
        // Matches `audio-repro.sh` (cr-444 Standards #6 & §10): unit impulse at the final sample
        // `n - 1` for `n = 1600` (exact hop multiple), `1601` (+1 sample), and `1759` (hop - 1).
        for n in [1600usize, 1601, 1759] {
            let mut sig = vec![0.0_f32; n];
            sig[n - 1] = 1.0;
            let stft = stft_complex(&sig, 1024, 1024, 160, true, StftPadMode::Reflect).unwrap();
            let recon = istft(&stft, 1024, 1024, 160, true, Some(n)).unwrap();
            assert_eq!(recon.len(), n);
            let max_err = sig
                .iter()
                .zip(&recon)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                (recon[n - 1] - 1.0).abs() < 1e-4 && max_err < 1e-4,
                "n={n}: recon[n-1]={}, max_err={max_err}",
                recon[n - 1]
            );
        }

        // Uncovered interior NOLA hole (hop > win_length -> zero window_sum_sq in gap) must error.
        let sig = vec![0.25_f32; 512];
        let stft = stft_complex(&sig, 64, 16, 48, true, StftPadMode::Reflect).unwrap();
        let err = istft(&stft, 64, 16, 48, true, Some(sig.len()))
            .expect_err("NOLA hole must return Error::Config");
        assert!(err.to_string().contains("NOLA"), "{err}");
    }
}
