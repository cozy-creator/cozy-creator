//! [`crate::mux::Mp4StreamWriter`] on a thread of its own.

use std::path::Path;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
    mpsc,
};
use std::thread;
use crate::{MediaError, Result};
use crate::mux::{DecodedAudioStereoF32, Mp4AudioConfig, Mp4StreamWriter, Mp4StreamWriterConfig};

/// Bounded-channel background MP4 encoder overlapping GPU frame generation with x264/AAC muxing.
///
/// Dropping without calling [`Self::finish_bytes`] aborts cleanly without blocking or panicking.
pub struct ThreadedMp4Muxer {
    tx: Option<mpsc::SyncSender<Option<Vec<u8>>>>,
    handle: Option<thread::JoinHandle<Result<Vec<u8>>>>,
    aborted: Arc<AtomicBool>,
    has_audio: bool,
    exact_fps: f64,
}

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
        let sound = active_audio.map(|a| {
            mux_cfg.audio = Mp4AudioConfig { sample_rate: a.sample_rate, ..Default::default() };
            let clamped = a.left.len().min(max_audio_samples(a.sample_rate));
            (&a.left[..clamped], &a.right[..clamped])
        });

        let mut writer = Mp4StreamWriter::start(mux_cfg, sound)?;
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

impl Drop for ThreadedMp4Muxer {
    fn drop(&mut self) {
        self.abort_inner();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_threaded_muxer_can_be_dropped_and_its_file_read() {
        if !crate::mux::ffmpeg_available() { return; }
        let dir = tempfile::tempdir().unwrap();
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
