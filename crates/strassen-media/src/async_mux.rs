//! Verified async MP4 muxer wrapping [`crate::mux::Mp4StreamWriter`] with OOM-retry `reset()`,
//! buffered stereo audio, strict `finish_verified()` checks, and packet-copy `splice_into`.

use std::path::PathBuf;
use serde::{Deserialize, Serialize};
use crate::{MediaError, Result};
#[cfg(feature = "ffmpeg")]
use {std::path::Path, crate::{audio::resample_stereo_planar, mux::{Mp4StreamWriter, Mp4StreamWriterConfig, splice_mp4_packet_copy}}};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MuxedMp4Info {
    pub output_path: PathBuf, pub frames_written: usize, pub audio_samples_written: usize,
    pub has_audio: bool, pub file_size_bytes: u64,
}
impl MuxedMp4Info {
    #[cfg(feature = "ffmpeg")]
    pub fn splice_into(&self, source_mp4: &Path, output_mp4: &Path, start_frame: u32, end_frame: u32, fps: u32) -> Result<Self> {
        splice_mp4_packet_copy(source_mp4, &self.output_path, output_mp4, start_frame, end_frame, fps)?;
        let file_size_bytes = std::fs::metadata(output_mp4)?.len();
        if file_size_bytes == 0 { return Err(MediaError::Runtime(format!("spliced MP4 {} is empty", output_mp4.display()))); }
        Ok(Self { output_path: output_mp4.to_path_buf(), file_size_bytes, ..self.clone() })
    }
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
    /// Finish this replacement clip and packet-copy splice it into `source_mp4`.
    pub fn splice_into(self, source_mp4: &Path, output_mp4: &Path, start_frame: u32, end_frame: u32, fps: u32) -> Result<MuxedMp4Info> {
        self.finish_verified()?.splice_into(source_mp4, output_mp4, start_frame, end_frame, fps)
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
    fn async_video_muxer_reset_verify_splice_and_ffmpeg_audio_decode() {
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
        let dec = crate::audio::decode_audio_stereo_f32(out_mp4.as_path(), 16_000).unwrap();
        assert!(dec.sample_rate == 16_000 && !dec.left.is_empty() && dec.left.len() == dec.right.len());
        let (rep_mp4, spliced_mp4) = (dir.path().join("rep.mp4"), dir.path().join("spliced.mp4"));
        let mut rep = AsyncVideoMuxer::start(Mp4StreamWriterConfig::new(&rep_mp4, 16, 16).with_preset("ultrafast")).unwrap();
        rep.push_rgb8_frames(&[240u8; 2 * 16 * 16 * 3], 2).unwrap();
        rep.set_audio_stereo_f32(&[0.05f32; 2 * 2_667], 32_000).unwrap();
        let spliced = rep.splice_into(&out_mp4, &spliced_mp4, 2, 4, 24).unwrap();
        assert!(spliced.file_size_bytes > 0 && spliced.output_path == spliced_mp4);
    }
}
