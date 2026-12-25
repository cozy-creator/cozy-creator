//! Verified async MP4 muxer wrapping [`crate::mux::Mp4StreamWriter`] with OOM-retry `reset()`,
//! buffered stereo audio, and strict `finish_verified()` checks.

#[cfg(feature = "ffmpeg")]
use std::path::Path;
use std::path::PathBuf;
#[cfg(feature = "ffmpeg")]
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
    mpsc,
};
#[cfg(feature = "ffmpeg")]
use std::thread;
use serde::{Deserialize, Serialize};
use crate::{MediaError, Result};
#[cfg(feature = "ffmpeg")]
use crate::{
    audio::resample_stereo_planar,
    mux::{DecodedAudioStereoF32, Mp4AudioConfig, Mp4StreamWriter, Mp4StreamWriterConfig},
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MuxedMp4Info {
    pub output_path: PathBuf, pub frames_written: usize, pub audio_samples_written: usize,
    pub has_audio: bool, pub file_size_bytes: u64,
}

/// Assert strict mux integrity: `frames_written > 0`, optional exact count, and audio integrity.
pub fn verify_mux_counts(
    frames_written: usize, audio_samples_written: usize, has_audio: bool, expected_frames: Option<usize>, expect_audio: bool,
) -> Result<()> {
    if frames_written == 0 || expected_frames.is_some_and(|exp| frames_written != exp) {
        return Err(MediaError::Runtime(format!("MP4 mux wrote {frames_written} frames (expected {expected_frames:?})")));
    }
    if has_audio != expect_audio || (expect_audio && audio_samples_written == 0) {
        return Err(MediaError::Runtime(format!("MP4 mux audio mismatch: has={has_audio} expect={expect_audio} samples={audio_samples_written}")));
    }
    Ok(())
}

/// Resilient async video muxer wrapping [`Mp4StreamWriter`] for streaming VAE decode + OOM retry.
#[cfg(feature = "ffmpeg")]
pub struct AsyncVideoMuxer {
    config: Mp4StreamWriterConfig, writer: Option<Mp4StreamWriter>,
    frames_written: usize, expected_frames: Option<usize>, pending_audio: Option<(Vec<f32>, Vec<f32>, u32)>,
}
#[cfg(feature = "ffmpeg")]
impl AsyncVideoMuxer {
    pub fn start(config: Mp4StreamWriterConfig) -> Result<Self> {
        Ok(Self { writer: Some(Mp4StreamWriter::start(config.clone())?), config, frames_written: 0, expected_frames: None, pending_audio: None })
    }
    pub fn with_expected_frames(mut self, expected_frames: usize) -> Self { self.expected_frames = Some(expected_frames); self }
    pub fn frames_written(&self) -> usize { self.frames_written }
    pub fn reset(&mut self) -> Result<()> {
        drop(self.writer.take());
        if self.config.output_path.exists() { let _ = std::fs::remove_file(&self.config.output_path); }
        self.frames_written = 0;
        self.writer = Some(Mp4StreamWriter::start(self.config.clone())?);
        Ok(())
    }
    pub fn push_rgb8_frames(&mut self, rgb8: &[u8], frame_count: usize) -> Result<()> {
        self.writer.as_mut().ok_or_else(|| MediaError::Runtime("AsyncVideoMuxer inactive".into()))?.push_rgb8_chunk(rgb8, frame_count)?;
        self.frames_written += frame_count; Ok(())
    }
    pub fn push_rgb8_frames_owned(&mut self, rgb8: Vec<u8>, frame_count: usize) -> Result<()> {
        self.writer.as_mut().ok_or_else(|| MediaError::Runtime("AsyncVideoMuxer inactive".into()))?.push_rgb8_chunk_owned(rgb8, frame_count)?;
        self.frames_written += frame_count; Ok(())
    }
    /// Attach planar stereo F32 PCM (`[left[0..n], right[0..n]]`) at `sample_rate` Hz.
    pub fn set_audio_stereo_f32(&mut self, stereo_planar_f32: &[f32], sample_rate: u32) -> Result<()> {
        if !stereo_planar_f32.len().is_multiple_of(2) { return Err(MediaError::Geometry("planar stereo len must be even".into())); }
        let n = stereo_planar_f32.len() / 2;
        self.set_audio_stereo_planar_f32(&stereo_planar_f32[..n], &stereo_planar_f32[n..], sample_rate)
    }
    /// Attach separate `(left, right)` stereo F32 PCM channels at `sample_rate` Hz.
    pub fn set_audio_stereo_planar_f32(&mut self, left: &[f32], right: &[f32], sample_rate: u32) -> Result<()> {
        let Some(ref a) = self.config.audio else { return Err(MediaError::Config("cannot set audio on silent muxer".into())); };
        if sample_rate == 0 || left.len() != right.len() || left.is_empty() || a.channels != 2 {
            return Err(MediaError::Config("invalid stereo audio or non-stereo config".into()));
        }
        self.pending_audio = Some((left.to_vec(), right.to_vec(), sample_rate)); Ok(())
    }
    /// Finalize MP4 container and assert `frames_written > 0`, audio integrity, and non-zero size.
    pub fn finish_verified(mut self) -> Result<MuxedMp4Info> {
        let mut writer = self.writer.take().ok_or_else(|| MediaError::Runtime("AsyncVideoMuxer already finished".into()))?;
        let expect_audio = self.config.audio.is_some();
        if let Some(ref a) = self.config.audio {
            let (left, right, sr) = self.pending_audio.take().ok_or_else(|| MediaError::Runtime("audio configured but not set".into()))?;
            let (l, r) = if sr == a.sample_rate { (left, right) } else { resample_stereo_planar(&left, &right, sr, a.sample_rate)? };
            writer.push_audio_stereo_f32(&l, &r)?;
        }
        if self.frames_written == 0 { return Err(MediaError::Runtime("MP4 mux verification failed: 0 frames written".into())); }
        let s = writer.finish()?;
        verify_mux_counts(s.frames_written, s.audio_samples_written, s.has_audio, self.expected_frames, expect_audio)?;
        let file_size_bytes = std::fs::metadata(&s.output_path)?.len();
        if file_size_bytes == 0 { return Err(MediaError::Runtime("MP4 mux output is 0 bytes".into())); }
        Ok(MuxedMp4Info { output_path: s.output_path, frames_written: s.frames_written, audio_samples_written: s.audio_samples_written, has_audio: s.has_audio, file_size_bytes })
    }
}

/// Bounded-channel background MP4 encoder overlapping GPU frame generation with x264/AAC muxing.
///
/// Dropping without calling [`Self::finish_bytes`] aborts cleanly without blocking or panicking.
#[cfg(feature = "ffmpeg")]
pub struct ThreadedMp4Muxer {
    tx: Option<mpsc::SyncSender<Option<Vec<u8>>>>,
    handle: Option<thread::JoinHandle<Result<Vec<u8>>>>,
    aborted: Arc<AtomicBool>,
    has_audio: bool,
    exact_fps: f64,
}

#[cfg(feature = "ffmpeg")]
impl ThreadedMp4Muxer {
    /// Start a bounded-channel background MP4 writer writing to `output_path`.
    #[allow(clippy::too_many_arguments)]
    pub fn start(
        output_path: &Path,
        width: u32,
        height: u32,
        fps: f64,
        fps_rational: Option<(u32, u32)>,
        expected_frames: usize,
        audio: Option<&DecodedAudioStereoF32>,
        channel_depth: usize,
    ) -> Result<Self> {
        let (mut mux_cfg, exact_fps) = match fps_rational {
            Some((num, den)) if num > 0 && den > 0 => (
                Mp4StreamWriterConfig::new(output_path, width, height)
                    .with_preset("ultrafast")
                    .with_fps_rational(num, den),
                f64::from(num) / f64::from(den),
            ),
            _ => {
                let rounded = if fps.is_finite() && fps > 0.0 {
                    fps.round().clamp(1.0, 240.0) as u32
                } else {
                    24
                };
                (
                    Mp4StreamWriterConfig::new(output_path, width, height)
                        .with_preset("ultrafast")
                        .with_fps(rounded),
                    f64::from(rounded),
                )
            }
        };
        let max_audio_samples = |sample_rate: u32| -> usize {
            ((expected_frames as f64 / exact_fps) * f64::from(sample_rate))
                .round()
                .max(0.0) as usize
        };
        let active_audio = audio.filter(|a| {
            !a.left.is_empty()
                && a.left.len() == a.right.len()
                && max_audio_samples(a.sample_rate) > 0
        });
        let has_audio = active_audio.is_some();
        let mux_audio = active_audio.map(|a| {
            let clamped = a
                .left
                .len()
                .min(a.right.len())
                .min(max_audio_samples(a.sample_rate));
            (a.left[..clamped].to_vec(), a.right[..clamped].to_vec())
        });
        mux_cfg = match active_audio {
            Some(a) => mux_cfg.with_audio(Some(Mp4AudioConfig {
                sample_rate: a.sample_rate,
                channels: 2,
                bitrate_kbps: 192,
            })),
            None => mux_cfg.with_silent(),
        };

        let mut writer = Mp4StreamWriter::start(mux_cfg)?;
        let (tx, rx) = mpsc::sync_channel::<Option<Vec<u8>>>(channel_depth.max(1));
        let aborted = Arc::new(AtomicBool::new(false));
        let aborted_w = Arc::clone(&aborted);
        let out_path = output_path.to_path_buf();
        let handle = thread::spawn(move || -> Result<Vec<u8>> {
            let mut commit = false;
            while let Ok(msg) = rx.recv() {
                if aborted_w.load(Ordering::Acquire) {
                    break;
                }
                match msg {
                    Some(rgb) => writer.push_rgb8_chunk_owned(rgb, 1)?,
                    None => {
                        commit = true;
                        break;
                    }
                }
            }
            if !commit || aborted_w.load(Ordering::Acquire) {
                drop(writer);
                return Ok(Vec::new());
            }
            if let Some((left, right)) = mux_audio {
                writer.push_audio_stereo_f32(&left, &right)?;
            }
            let _ = writer.finish()?;
            Ok(std::fs::read(&out_path)?)
        });

        Ok(Self {
            tx: Some(tx),
            handle: Some(handle),
            aborted,
            has_audio,
            exact_fps,
        })
    }

    #[inline]
    pub fn has_audio(&self) -> bool {
        self.has_audio
    }

    #[inline]
    pub fn exact_fps(&self) -> f64 {
        self.exact_fps
    }

    /// Push one packed RGB8 frame (`width * height * 3` bytes) to the background muxer thread.
    pub fn push_rgb8_frame(&mut self, rgb: Vec<u8>) -> Result<()> {
        let Some(tx) = self.tx.as_ref() else {
            return Err(MediaError::Runtime("ThreadedMp4Muxer is closed".into()));
        };
        if tx.send(Some(rgb)).is_err() {
            drop(self.tx.take());
            if let Some(handle) = self.handle.take() {
                match handle.join() {
                    Ok(Err(err)) => return Err(err),
                    Ok(Ok(_)) => {}
                    Err(_) => {
                        return Err(MediaError::Runtime("MP4 mux worker panicked".into()));
                    }
                }
            }
            return Err(MediaError::Runtime(
                "MP4 mux worker exited unexpectedly".into(),
            ));
        }
        Ok(())
    }

    /// Abort encoding and reap the background worker thread cleanly without finalizing the MP4.
    pub fn abort(mut self) {
        self.abort_inner();
    }

    fn abort_inner(&mut self) {
        self.aborted.store(true, Ordering::Release);
        drop(self.tx.take());
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }

    /// Commit all queued frames (plus clamped stereo audio if present) and return the MP4 bytes.
    pub fn finish_bytes(mut self) -> Result<Vec<u8>> {
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(None);
        }
        let Some(handle) = self.handle.take() else {
            return Err(MediaError::Runtime(
                "ThreadedMp4Muxer already finished or aborted".into(),
            ));
        };
        handle
            .join()
            .map_err(|_| MediaError::Runtime("MP4 mux worker panicked".into()))?
    }
}

#[cfg(feature = "ffmpeg")]
impl Drop for ThreadedMp4Muxer {
    fn drop(&mut self) {
        self.abort_inner();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn verify_mux_counts_enforces_frames_and_audio() {
        assert!(verify_mux_counts(24, 32_000, true, Some(24), true).is_ok() && verify_mux_counts(24, 0, false, Some(24), false).is_ok());
        assert!(verify_mux_counts(0, 32_000, true, None, true).is_err() && verify_mux_counts(23, 32_000, true, Some(24), true).is_err() && verify_mux_counts(24, 0, true, Some(24), true).is_err() && verify_mux_counts(24, 0, false, Some(24), true).is_err());
    }
    #[cfg(feature = "ffmpeg")]
    #[test]
    fn async_video_muxer_reset_verify_and_ffmpeg_audio_decode() {
        if !crate::mux::ffmpeg_available() { return; }
        let dir = tempfile::tempdir().unwrap();
        let out_mp4 = dir.path().join("av.mp4");
        let cfg = Mp4StreamWriterConfig::new(&out_mp4, 16, 16).with_preset("ultrafast");
        assert!(AsyncVideoMuxer::start(cfg.clone()).unwrap().finish_verified().is_err());
        let mut muxer = AsyncVideoMuxer::start(cfg).unwrap().with_expected_frames(6);
        muxer.push_rgb8_frames(&[64u8; 16 * 16 * 3], 1).unwrap();
        muxer.reset().unwrap();
        assert_eq!(muxer.frames_written(), 0);
        muxer.push_rgb8_frames(&[180u8; 6 * 16 * 16 * 3], 6).unwrap();
        muxer.set_audio_stereo_f32(&[0.1f32; 2 * 8_000], 32_000).unwrap();
        let info = muxer.finish_verified().unwrap();
        assert!(info.frames_written == 6 && info.audio_samples_written == 8_000 && info.has_audio && info.file_size_bytes > 0);
        let dec = crate::mux::Mp4Reader::read_audio_stereo_f32(&out_mp4, 16_000, None, None).unwrap();
        assert!(dec.sample_rate == 16_000 && !dec.left.is_empty() && dec.left.len() == dec.right.len());

        // ThreadedMp4Muxer: Drop abort leaves no hang/panic, and finish_bytes produces decodable MP4.
        let abort_mp4 = dir.path().join("abort.mp4");
        {
            let mut m = ThreadedMp4Muxer::start(&abort_mp4, 16, 16, 24.0, Some((24, 1)), 4, None, 2).unwrap();
            assert!(!m.has_audio());
            assert_eq!(m.exact_fps(), 24.0);
            m.push_rgb8_frame(vec![32u8; 16 * 16 * 3]).unwrap();
        }
        let threaded_mp4 = dir.path().join("threaded.mp4");
        let audio = DecodedAudioStereoF32 {
            sample_rate: 48_000,
            left: vec![0.05; 48_000],
            right: vec![-0.05; 48_000],
        };
        let mut m = ThreadedMp4Muxer::start(&threaded_mp4, 16, 16, 24.0, Some((24, 1)), 4, Some(&audio), 2).unwrap();
        assert!(m.has_audio());
        for _ in 0..4 {
            m.push_rgb8_frame(vec![120u8; 16 * 16 * 3]).unwrap();
        }
        let bytes = m.finish_bytes().unwrap();
        assert!(!bytes.is_empty());
        let decoded = crate::video::decode_video_file_rgb8_with_audio(&threaded_mp4, None).unwrap();
        assert_eq!((decoded.width, decoded.height, decoded.frames.len()), (16, 16, 4));
        assert!(decoded.audio.is_some());
    }
}
