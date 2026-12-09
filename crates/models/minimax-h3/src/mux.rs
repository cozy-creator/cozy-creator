//! Streaming BT.709 H.264/AAC MP4 muxer, rational A/V clock sync, crossfaders, shot-cut
//! detector, packet-copy `retake` splicer, and `Mp4Reader` for MiniMax-H3 (`xs-238`).
//!
//! Generic media I/O (`Rational`, crossfaders, shot-cut detector, `Mp4StreamWriter`, `Mp4Reader`,
//! and hardened packet-copy MP4 splicing) lives in `strassen-media`; this module keeps
//! MiniMax-H3's exact `5/3` ticks/frame `AvClock`, `CarrySpec`, `AvSegmentPlan`, and H3 defaults.

use std::path::Path;

use serde::{Deserialize, Serialize};
pub use strassen_media::mux::{
    DecodedAudioStereoF32, DecodedVideoRgb8, Mp4AudioConfig, Mp4Probe, Mp4Reader, Mp4StreamWriter,
    Mp4StreamWriterConfig, Mp4WriteSummary, VideoColorRange, ffmpeg_available, ffprobe_available,
};
pub use strassen_media::rational::Rational;

use crate::{
    H3_AUDIO_LATENTS_PER_SECOND, H3_AUDIO_SAMPLING_RATE, H3_FPS, H3_FRAMES_PER_CHUNK,
    H3_LATENTS_PER_CHUNK, H3_MAX_FRAMES, H3_MIN_FRAMES, MinimaxH3Error, Result,
};

/// Default video crossfade length in frames (Herrgotts' 4-frame linear crossfade).
pub const CROSSFADE_VIDEO_FRAMES: usize = 4;
/// Default equal-power audio crossfade duration at 32 kHz (`40 ms = 1/25 s = 1280` samples).
pub const CROSSFADE_AUDIO_SAMPLES_32K: usize = (H3_AUDIO_SAMPLING_RATE as usize) / 25;
/// One second of carried sound in frames (24) and audio ticks (40).
pub const AUDIO_CARRY_FRAMES: u32 = H3_FPS;
pub const AUDIO_CARRY_TICKS: u32 = H3_AUDIO_LATENTS_PER_SECOND;
/// Allowed cycle-aligned picture carry windows (`17k + 5` frames -> `7, 12, 17` latents).
pub const CONTEXT_CARRY_FRAMES: [u32; 3] = [22, 39, 56];
/// Exact MiniMax-H3 audio ticks per video frame (`40 / 24 = 5 / 3`).
pub const H3_TICKS_PER_FRAME: Rational = Rational::from_ratio_const(5, 3);

// ============================================================================
// Zero-Drift MiniMax-H3 A/V Clock (`AvClock`, `CarrySpec`, `AvSegmentPlan`)
// ============================================================================

/// What a segment carries from its predecessor (picture window and/or 1 s of sound).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CarrySpec {
    pub frames: u32,
    pub audio: bool,
}

impl CarrySpec {
    pub const NONE: Self = Self {
        frames: 0,
        audio: false,
    };

    pub fn new(frames: u32, audio: bool) -> Result<Self> {
        let spec = Self { frames, audio };
        spec.validate()?;
        Ok(spec)
    }

    pub fn validate(self) -> Result<()> {
        if self.frames != 0 && !CONTEXT_CARRY_FRAMES.contains(&self.frames) {
            return Err(MinimaxH3Error::Geometry(format!(
                "carried picture window must be 0, 22, 39, or 56 frames (got {})",
                self.frames
            )));
        }
        Ok(())
    }

    #[inline]
    pub const fn is_active(self) -> bool {
        self.frames > 0 || self.audio
    }

    /// Regenerated, cut head frames needed for this carry (`frames`, or `24` for audio-only).
    #[inline]
    pub const fn head_frames(self) -> u32 {
        if self.frames > 0 {
            self.frames
        } else if self.audio {
            AUDIO_CARRY_FRAMES
        } else {
            0
        }
    }
}

/// Exact audio tick count for `frames` video frames at 24 fps / 40 Hz (`(5 * frames + 1) / 3`).
#[inline]
pub const fn audio_ticks_for_frames(frames: u32) -> u32 {
    (5 * frames + 1) / 3
}

/// Snap a frame count up onto MiniMax-H3's `17n + 5` video VAE grid.
#[inline]
pub const fn align_up_17n_plus_5(frames: u32) -> u32 {
    let rem = frames % H3_FRAMES_PER_CHUNK;
    let add = (H3_LATENTS_PER_CHUNK + H3_FRAMES_PER_CHUNK - rem) % H3_FRAMES_PER_CHUNK;
    frames + add
}

/// One segment's exact rational A/V clock plan (matches `continuation.py::ContinuationPlan`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AvSegmentPlan {
    pub new_frames: u32,
    pub carried: CarrySpec,
    pub successor: CarrySpec,
    pub suffix: CarrySpec,
    pub tail: u32,
}

impl AvSegmentPlan {
    pub fn new(
        new_frames: u32,
        carried: CarrySpec,
        successor: CarrySpec,
        suffix: CarrySpec,
        tail: u32,
    ) -> Result<Self> {
        let plan = Self {
            new_frames,
            carried,
            successor,
            suffix,
            tail,
        };
        plan.validate()?;
        Ok(plan)
    }

    pub fn validate(&self) -> Result<()> {
        self.carried.validate()?;
        self.successor.validate()?;
        self.suffix.validate()?;
        if self.new_frames == 0 {
            return Err(MinimaxH3Error::Geometry(
                "AvSegmentPlan requires new_frames >= 1".into(),
            ));
        }
        if self.cut_tail() > 0 && self.successor.is_active() {
            return Err(MinimaxH3Error::Geometry(
                "a segment cutting its tail cannot carry to a successor".into(),
            ));
        }
        if self.suffix.is_active()
            && (self.suffix.frames == 0
                || self.tail > self.suffix.frames
                || self.sample_frames()
                    != self.prefix_frames() + self.new_frames + self.suffix.frames)
        {
            return Err(MinimaxH3Error::Geometry(
                "suffix must align exactly to the sample's final whole VAE cycles".into(),
            ));
        }
        let sf = self.sample_frames();
        if !(H3_MIN_FRAMES..=H3_MAX_FRAMES).contains(&sf) {
            return Err(MinimaxH3Error::Geometry(format!(
                "sample_frames ({sf}) outside supported MiniMax-H3 envelope [{H3_MIN_FRAMES}, {H3_MAX_FRAMES}]"
            )));
        }
        Ok(())
    }

    #[inline]
    pub const fn prefix_frames(&self) -> u32 {
        self.carried.head_frames()
    }

    #[inline]
    pub const fn cut_tail(&self) -> u32 {
        if self.tail > self.suffix.frames {
            self.tail
        } else {
            self.suffix.frames
        }
    }

    #[inline]
    pub const fn sample_frames(&self) -> u32 {
        align_up_17n_plus_5(self.prefix_frames() + self.new_frames + self.cut_tail())
    }

    #[inline]
    pub const fn delivery_end(&self) -> u32 {
        if self.cut_tail() > 0 {
            self.prefix_frames() + self.new_frames
        } else if self.successor.audio && self.successor.frames == 0 {
            let sf = self.sample_frames();
            let covered = 3 * audio_ticks_for_frames(sf) / 5;
            if covered < sf { covered } else { sf }
        } else {
            self.sample_frames()
        }
    }

    #[inline]
    pub const fn delivered_frames(&self) -> u32 {
        self.delivery_end() - self.prefix_frames()
    }

    /// Delivered audio end position in exact rational ticks.
    pub fn sound_end(&self) -> Result<Rational> {
        let picture =
            H3_TICKS_PER_FRAME.checked_mul(Rational::from_int(i64::from(self.delivery_end())))?;
        if !self.successor.audio {
            return Ok(picture);
        }
        let sampled_ticks = i64::from(audio_ticks_for_frames(self.sample_frames()));
        let end_tick = sampled_ticks.min(picture.ceil());
        Ok(Rational::from_int(end_tick))
    }

    /// Exact sub-tick offset (`sound_end - 5/3 * delivery_end`), always in `[-1/3, +1/3]` ticks!
    pub fn exit_offset(&self) -> Result<Rational> {
        let picture =
            H3_TICKS_PER_FRAME.checked_mul(Rational::from_int(i64::from(self.delivery_end())))?;
        Ok(self.sound_end()?.checked_sub(picture)?)
    }

    /// Exact `[start_sample, end_sample)` range at `sample_rate` (32 kHz -> 800 samples/tick).
    pub fn audio_sample_range(
        &self,
        entry_offset: Rational,
        sample_rate: u32,
    ) -> Result<(usize, usize)> {
        let prefix_ticks =
            H3_TICKS_PER_FRAME.checked_mul(Rational::from_int(i64::from(self.prefix_frames())))?;
        let start = if self.carried.audio {
            prefix_ticks.checked_add(entry_offset)?
        } else {
            prefix_ticks
        };
        if start < Rational::ZERO {
            return Err(MinimaxH3Error::Geometry(
                "carried sound ends before segment begins".into(),
            ));
        }
        let end = self.sound_end()?;
        let per_tick = Rational::new(i64::from(sample_rate), i64::from(H3_AUDIO_LATENTS_PER_SECOND))?;
        let s_idx = start.checked_mul(per_tick)?.round_ties_to_even();
        let e_idx = end.checked_mul(per_tick)?.round_ties_to_even();
        if s_idx < 0 || e_idx < s_idx {
            return Err(MinimaxH3Error::Geometry(format!(
                "invalid audio sample range [{s_idx}, {e_idx})"
            )));
        }
        Ok((s_idx as usize, e_idx as usize))
    }
}

/// Per-segment video/audio slice produced by [`AvClock::step_segment`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SegmentAvSlice {
    pub sample_frames: u32,
    pub prefix_frames: u32,
    pub delivery_end: u32,
    pub delivered_frames: u32,
    pub audio_start_sample: usize,
    pub audio_end_sample: usize,
    pub delivered_audio_ticks: Rational,
    pub entry_offset: Rational,
    pub exit_offset: Rational,
}

/// Cumulative zero-drift A/V clock tracker across chained MiniMax-H3 continuations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AvClock {
    pub fps: u32,
    pub sample_rate: u32,
    pub total_frames: u64,
    pub total_audio_ticks: Rational,
    pub total_audio_samples: u64,
    pub audio_offset: Rational,
}

impl Default for AvClock {
    fn default() -> Self {
        Self::new()
    }
}

impl AvClock {
    pub const fn new() -> Self {
        Self {
            fps: H3_FPS,
            sample_rate: H3_AUDIO_SAMPLING_RATE,
            total_frames: 0,
            total_audio_ticks: Rational::ZERO,
            total_audio_samples: 0,
            audio_offset: Rational::ZERO,
        }
    }

    /// Advance the clock by one segment plan, enforcing `exit_offset ∈ [-1/3, +1/3]` ticks and
    /// accumulating exact rational audio ticks, video frames, and cumulative target PCM samples.
    pub fn step_segment(&mut self, plan: AvSegmentPlan) -> Result<SegmentAvSlice> {
        plan.validate()?;
        let entry_offset = self.audio_offset;
        let (audio_start_sample, audio_end_sample) =
            plan.audio_sample_range(entry_offset, self.sample_rate)?;
        let exit_offset = plan.exit_offset()?;

        let third = Rational::new(1, 3)?;
        let neg_third = Rational::new(-1, 3)?;
        if exit_offset < neg_third || exit_offset > third || 3 % exit_offset.den() != 0 {
            return Err(MinimaxH3Error::Geometry(format!(
                "exit_offset {exit_offset} violated [-1/3, +1/3] tick invariant"
            )));
        }

        let prefix_ticks =
            H3_TICKS_PER_FRAME.checked_mul(Rational::from_int(i64::from(plan.prefix_frames())))?;
        let start_ticks = if plan.carried.audio {
            prefix_ticks.checked_add(entry_offset)?
        } else {
            prefix_ticks
        };
        let delivered_audio_ticks = plan.sound_end()?.checked_sub(start_ticks)?;

        let delivered_frames = plan.delivered_frames();
        self.total_frames += u64::from(delivered_frames);
        self.total_audio_ticks = self.total_audio_ticks.checked_add(delivered_audio_ticks)?;
        let per_tick = Rational::new(
            i64::from(self.sample_rate),
            i64::from(H3_AUDIO_LATENTS_PER_SECOND),
        )?;
        self.total_audio_samples = self
            .total_audio_ticks
            .checked_mul(per_tick)?
            .round_ties_to_even()
            .max(0) as u64;
        self.audio_offset = if plan.successor.audio {
            exit_offset
        } else {
            Rational::ZERO
        };

        Ok(SegmentAvSlice {
            sample_frames: plan.sample_frames(),
            prefix_frames: plan.prefix_frames(),
            delivery_end: plan.delivery_end(),
            delivered_frames,
            audio_start_sample,
            audio_end_sample,
            delivered_audio_ticks,
            entry_offset,
            exit_offset,
        })
    }

    /// Exact A/V drift in seconds (`total_audio_samples / sample_rate - total_frames / fps`).
    pub fn drift_seconds(&self) -> f64 {
        let audio_s = (self.total_audio_samples as f64) / f64::from(self.sample_rate);
        let video_s = (self.total_frames as f64) / f64::from(self.fps);
        audio_s - video_s
    }

    /// Exact rational drift in ticks (`total_audio_ticks - 5/3 * total_frames`), which telescopes
    /// identically to `audio_offset ∈ [-1/3, +1/3]` across arbitrary continuation chains!
    pub fn drift_ticks(&self) -> Result<Rational> {
        let v_ticks =
            H3_TICKS_PER_FRAME.checked_mul(Rational::from_int(self.total_frames as i64))?;
        Ok(self.total_audio_ticks.checked_sub(v_ticks)?)
    }
}

// ============================================================================
// Delegated Pure-Rust Crossfaders, Shot-Cut Detector & Packet-Copy Splicer
// ============================================================================

/// 4-frame (or arbitrary `n`-frame) linear RGB8 video crossfade matching `shot.py::_faded`:
/// for frame `k` in `0..n`, `w = (k + 1) / (n + 1)` (`0.2, 0.4, 0.6, 0.8` for `n = 4`),
/// `out[k] = round((1 - w) * from[k] + w * to[k])`.
pub fn crossfade_video_frames_rgb8(
    from_frames: &[&[u8]],
    to_frames: &[&[u8]],
    width: u32,
    height: u32,
) -> Result<Vec<Vec<u8>>> {
    Ok(strassen_media::mux::crossfade_video_frames_rgb8(
        from_frames,
        to_frames,
        width,
        height,
        true,
    )?)
}

/// 40 ms (`1280` samples @ 32 kHz, or arbitrary length) equal-power cosine/sine stereo F32
/// audio crossfade matching `shot.py::crossfade` (`OpenInterval` phase).
pub fn crossfade_audio_stereo_f32(
    from: [&[f32]; 2],
    to: [&[f32]; 2],
) -> Result<[Vec<f32>; 2]> {
    Ok(strassen_media::mux::crossfade_audio_stereo_f32(
        from,
        to,
        strassen_media::mux::AudioCrossfadePhase::OpenInterval,
    )?)
}

/// Splice two stereo F32 buffers `[left, right]` with an equal-power cosine/sine overlap of
/// `fade_samples` (default [`CROSSFADE_AUDIO_SAMPLES_32K`] = 1,280 samples @ 32 kHz).
pub fn splice_audio_crossfade_stereo_f32(
    a: [&[f32]; 2],
    b: [&[f32]; 2],
    fade_samples: usize,
) -> Result<[Vec<f32>; 2]> {
    Ok(strassen_media::mux::splice_audio_crossfade_stereo_f32(
        a,
        b,
        fade_samples,
        strassen_media::mux::AudioCrossfadePhase::OpenInterval,
    )?)
}

/// Detect shot-cut frame indices (first frame opening a new shot) across consecutive RGB8 frames.
pub fn detect_shot_cuts(frames: &[&[u8]], width: u32, height: u32) -> Result<Vec<usize>> {
    Ok(strassen_media::mux::detect_shot_cuts(frames, width, height)?)
}

/// Find the closest detected shot cut within `snap_radius` frames (default `17`) of `target_frame`
/// for `retake` suffix branching.
pub fn find_shot_cut_near(
    frames: &[&[u8]],
    width: u32,
    height: u32,
    target_frame: usize,
    snap_radius: usize,
) -> Result<Option<usize>> {
    Ok(strassen_media::mux::find_shot_cut_near(
        frames,
        width,
        height,
        target_frame,
        snap_radius,
    )?)
}

/// Splice `replacement_mp4` into `source_mp4` over frame range `[start_frame, end_frame)` at
/// `fps`, stream-copying outside packets untouched via hardened `strassen-media`.
pub fn splice_retake_mp4(
    source_mp4: &Path,
    replacement_mp4: &Path,
    output_mp4: &Path,
    start_frame: u32,
    end_frame: u32,
    fps: u32,
) -> Result<()> {
    Ok(strassen_media::mux::splice_mp4_packet_copy(
        source_mp4,
        replacement_mp4,
        output_mp4,
        start_frame,
        end_frame,
        fps,
    )?)
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    static TEST_TMP_COUNTER: AtomicU64 = AtomicU64::new(1);

    #[test]
    fn rational_av_clock_zero_drift_over_10_chained_continuations() {
        let mut clock = AvClock::new();
        let carry_39 = CarrySpec::new(39, true).unwrap();
        let carry_22 = CarrySpec::new(22, true).unwrap();
        let third = Rational::new(1, 3).unwrap();
        let neg_third = Rational::new(-1, 3).unwrap();

        let segment_new_frames = [124u32, 120, 144, 168, 192, 120, 216, 144, 120, 144];
        for (i, &nf) in segment_new_frames.iter().enumerate() {
            let carried = if i == 0 {
                CarrySpec::NONE
            } else if i % 2 == 0 {
                carry_22
            } else {
                carry_39
            };
            let successor = if i + 1 == segment_new_frames.len() {
                CarrySpec::NONE
            } else if (i + 1) % 2 == 0 {
                carry_22
            } else {
                carry_39
            };
            let plan = AvSegmentPlan::new(nf, carried, successor, CarrySpec::NONE, 0)
                .unwrap_or_else(|e| panic!("segment {i} plan failed: {e}"));
            let slice = clock
                .step_segment(plan)
                .unwrap_or_else(|e| panic!("segment {i} step failed: {e}"));

            assert!(
                slice.exit_offset >= neg_third && slice.exit_offset <= third,
                "segment {i}: exit_offset {} out of [-1/3, +1/3]",
                slice.exit_offset
            );
            assert_eq!(3 % slice.exit_offset.den(), 0);
            let drift_ticks = clock.drift_ticks().unwrap();
            assert_eq!(drift_ticks, slice.exit_offset);
            assert!(
                drift_ticks >= neg_third && drift_ticks <= third,
                "segment {i}: cumulative drift_ticks {drift_ticks} exceeded ±1/3 tick"
            );
            assert!(
                clock.drift_seconds().abs() <= (1.0 / 120.0) + 1e-4,
                "segment {i}: cumulative drift {} s > 8.33 ms",
                clock.drift_seconds()
            );
        }
        assert_eq!(clock.drift_ticks().unwrap(), Rational::ZERO);
        assert!(
            clock.drift_seconds().abs() < 1e-4,
            "final chain drift {} s should be ~0",
            clock.drift_seconds()
        );
    }

    #[test]
    fn video_4_frame_linear_crossfade_and_audio_40ms_equal_power_crossfade() {
        let (w, h) = (4u32, 4u32);
        let len = (w * h * 3) as usize;
        let black = vec![0u8; len];
        let white = vec![250u8; len];
        let from = [
            black.as_slice(),
            black.as_slice(),
            black.as_slice(),
            black.as_slice(),
        ];
        let to = [
            white.as_slice(),
            white.as_slice(),
            white.as_slice(),
            white.as_slice(),
        ];
        let mixed = crossfade_video_frames_rgb8(&from, &to, w, h).unwrap();
        assert_eq!(mixed.len(), CROSSFADE_VIDEO_FRAMES);
        let expected_vals = [50u8, 100, 150, 200];
        for (k, &exp) in expected_vals.iter().enumerate() {
            assert!(mixed[k].iter().all(|&p| p == exp), "frame {k} expected {exp}");
        }

        let n = CROSSFADE_AUDIO_SAMPLES_32K;
        assert_eq!(n, 1280);
        let ones = vec![1.0f32; n];
        let zeros = vec![0.0f32; n];
        let [out_l, out_r] = crossfade_audio_stereo_f32([&ones, &zeros], [&zeros, &ones]).unwrap();
        for i in 0..n {
            let energy = out_l[i] * out_l[i] + out_r[i] * out_r[i];
            assert!(
                (energy - 1.0).abs() < 1e-5,
                "sample {i}: equal-power energy {energy} != 1.0"
            );
        }
        assert!(out_l[0] > 0.99 && out_l[n - 1] < 0.01);
        assert!(out_r[0] < 0.01 && out_r[n - 1] > 0.99);

        let a_l = vec![0.25f32; 2000];
        let a_r = vec![0.25f32; 2000];
        let b_l = vec![0.75f32; 2000];
        let b_r = vec![0.75f32; 2000];
        let [sl, sr] =
            splice_audio_crossfade_stereo_f32([&a_l, &a_r], [&b_l, &b_r], n).unwrap();
        assert_eq!(sl.len(), 2000 + 2000 - n);
        assert_eq!(sr.len(), 2000 + 2000 - n);
    }

    #[test]
    fn shot_cut_detector_distinguishes_steady_flash_and_abrupt_cut() {
        let (w, h) = (64u32, 64u32);
        let n_bytes = (w * h * 3) as usize;
        let scene_a: Vec<u8> = (0..n_bytes)
            .map(|i| match i % 3 {
                0 => 20,
                1 => 40,
                _ => 210,
            })
            .collect();
        let scene_b: Vec<u8> = (0..n_bytes)
            .map(|i| match i % 3 {
                0 => 235,
                1 => 190,
                _ => 15,
            })
            .collect();
        let flash = vec![255u8; n_bytes];

        let steady: Vec<&[u8]> = vec![scene_a.as_slice(); 20];
        assert!(detect_shot_cuts(&steady, w, h).unwrap().is_empty());

        let mut with_flash: Vec<&[u8]> = vec![scene_a.as_slice(); 20];
        with_flash[10] = flash.as_slice();
        assert!(detect_shot_cuts(&with_flash, w, h).unwrap().is_empty());

        let mut with_cut: Vec<&[u8]> = Vec::with_capacity(24);
        for i in 0..24 {
            with_cut.push(if i < 12 {
                scene_a.as_slice()
            } else {
                scene_b.as_slice()
            });
        }
        let cuts = detect_shot_cuts(&with_cut, w, h).unwrap();
        assert_eq!(cuts, vec![12]);
        assert_eq!(find_shot_cut_near(&with_cut, w, h, 15, 17).unwrap(), Some(12));
        assert_eq!(find_shot_cut_near(&with_cut, w, h, 2, 3).unwrap(), None);
    }

    #[test]
    fn live_ffmpeg_roundtrip_av_orbit_and_retake_splice() {
        if !ffmpeg_available() || !ffprobe_available() {
            eprintln!("skipping live ffmpeg round-trip test: ffmpeg/ffprobe not on PATH");
            return;
        }
        let tmp_dir = std::env::temp_dir().join(format!(
            "cozy_h3_mux_test_{}_{}",
            std::process::id(),
            TEST_TMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&tmp_dir).unwrap();

        let (w, h) = (64u32, 64u32);
        let frame_bytes = (w * h * 3) as usize;
        let total_frames = 24usize;

        let av_path = tmp_dir.join("clip_av.mp4");
        let meta_json = r#"{"model":"minimax-h3","track":"d"}"#;
        let mut writer = Mp4StreamWriter::start(
            Mp4StreamWriterConfig::new(&av_path, w, h)
                .with_preset("ultrafast")
                .with_metadata_tag("comment", meta_json),
        )
        .expect("start av writer");

        for chunk_idx in 0..3 {
            let mut chunk = Vec::with_capacity(8 * frame_bytes);
            for f in 0..8 {
                let val = ((chunk_idx * 8 + f) * 10).min(255) as u8;
                chunk.extend(std::iter::repeat_n(val, frame_bytes));
            }
            writer.push_rgb8_chunk(&chunk, 8).expect("push 8-frame chunk");
        }
        let n_audio = H3_AUDIO_SAMPLING_RATE as usize;
        let left: Vec<f32> = (0..n_audio)
            .map(|i| 0.3 * (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / 32_000.0).sin())
            .collect();
        let right: Vec<f32> = (0..n_audio)
            .map(|i| 0.3 * (2.0 * std::f32::consts::PI * 660.0 * (i as f32) / 32_000.0).sin())
            .collect();
        writer
            .push_audio_stereo_f32(&left, &right)
            .expect("push stereo f32 audio");
        let summary = writer.finish().expect("finish av mp4");
        assert_eq!(summary.frames_written, total_frames);
        assert_eq!(summary.audio_samples_written, n_audio);
        assert!(summary.has_audio);

        let probe = Mp4Reader::probe(&av_path).expect("probe av mp4");
        assert_eq!(probe.width, w);
        assert_eq!(probe.height, h);
        assert!((probe.fps() - 24.0).abs() < 0.01);
        assert_eq!(probe.frame_count, Some(total_frames as u64));
        assert!(probe.has_audio);
        assert_eq!(probe.audio_sample_rate, Some(H3_AUDIO_SAMPLING_RATE));
        assert_eq!(probe.audio_channels, Some(2));
        assert_eq!(probe.color_space.as_deref(), Some("bt709"));
        assert_eq!(probe.color_range.as_deref(), Some("pc"));
        assert_eq!(
            probe.metadata.get("comment").map(String::as_str),
            Some(meta_json)
        );

        let decoded_vid = Mp4Reader::read_video_frames_rgb8(&av_path, 0, Some(8)).unwrap();
        assert_eq!(decoded_vid.frame_count, 8);
        assert_eq!(decoded_vid.frame(0).unwrap().len(), frame_bytes);

        let decoded_aud =
            Mp4Reader::read_audio_stereo_f32(&av_path, H3_AUDIO_SAMPLING_RATE, None, None).unwrap();
        assert_eq!(decoded_aud.sample_rate, H3_AUDIO_SAMPLING_RATE);
        assert!(
            decoded_aud.left.len() >= n_audio - 2048,
            "decoded audio samples {} too short",
            decoded_aud.left.len()
        );
        assert_eq!(decoded_aud.left.len(), decoded_aud.right.len());

        let orbit_path = tmp_dir.join("orbit_silent.mp4");
        let mut orbit_writer = Mp4StreamWriter::start(
            Mp4StreamWriterConfig::orbit_silent(&orbit_path, w, h).with_preset("ultrafast"),
        )
        .expect("start orbit writer");
        let chunk = vec![128u8; 8 * frame_bytes];
        orbit_writer.push_rgb8_chunk(&chunk, 8).unwrap();
        assert!(orbit_writer.push_audio_stereo_f32(&[0.0; 16], &[0.0; 16]).is_err());
        let orbit_sum = orbit_writer.finish().expect("finish orbit mp4");
        assert!(!orbit_sum.has_audio);
        assert_eq!(orbit_sum.frames_written, 8);

        let orbit_probe = Mp4Reader::probe(&orbit_path).expect("probe orbit mp4");
        assert!(!orbit_probe.has_audio);
        assert_eq!(orbit_probe.frame_count, Some(8));

        let rep_path = tmp_dir.join("retake_rep.mp4");
        let mut rep_writer = Mp4StreamWriter::start(
            Mp4StreamWriterConfig::orbit_silent(&rep_path, w, h).with_preset("ultrafast"),
        )
        .unwrap();
        rep_writer
            .push_rgb8_chunk(&vec![220u8; 4 * frame_bytes], 4)
            .unwrap();
        rep_writer.finish().unwrap();

        let spliced_path = tmp_dir.join("spliced.mp4");
        splice_retake_mp4(&orbit_path, &rep_path, &spliced_path, 2, 6, H3_FPS)
            .expect("splice_retake_mp4");
        let spliced_probe = Mp4Reader::probe(&spliced_path).expect("probe spliced mp4");
        assert_eq!(spliced_probe.width, w);
        assert_eq!(spliced_probe.height, h);
        assert!(spliced_probe.frame_count.unwrap_or(0) >= 6);

        let zero_vid = Mp4Reader::read_video_frames_rgb8(&orbit_path, 0, Some(0)).unwrap();
        assert_eq!(zero_vid.frame_count, 0);
        assert_eq!((zero_vid.width, zero_vid.height), (w, h));
        assert!(zero_vid.data.is_empty());

        assert!(splice_retake_mp4(&orbit_path, &rep_path, &orbit_path, 2, 6, H3_FPS).is_err());
        assert!(splice_retake_mp4(&orbit_path, &rep_path, &rep_path, 2, 6, H3_FPS).is_err());

        let weird_path = tmp_dir.join("-http:weird_clip.mp4");
        let mut weird_writer = Mp4StreamWriter::start(
            Mp4StreamWriterConfig::orbit_silent(&weird_path, w, h).with_preset("ultrafast"),
        )
        .expect("start weird-filename writer");
        weird_writer.push_rgb8_chunk(&chunk, 8).unwrap();
        weird_writer.finish().expect("finish weird-filename mp4");
        let weird_probe = Mp4Reader::probe(&weird_path).expect("probe weird-filename mp4");
        assert_eq!(weird_probe.frame_count, Some(8));

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn mux_guards_reject_invalid_carry_extreme_aspect_and_mono_stereo_mismatch() {
        // 1. Direct-struct `AvSegmentPlan` with invalid `CarrySpec` is rejected by `validate()`.
        let bad_plan = AvSegmentPlan {
            new_frames: 124,
            carried: CarrySpec {
                frames: 10,
                audio: false,
            },
            successor: CarrySpec::NONE,
            suffix: CarrySpec::NONE,
            tail: 0,
        };
        assert!(bad_plan.validate().is_err());

        // 2. Extreme >64:1 aspect ratio (`128x1`) produces finite zero cuts (no 0/0 NaN).
        let strip = vec![100u8; 128 * 3];
        let frames = [strip.as_slice(), strip.as_slice(), strip.as_slice()];
        assert!(detect_shot_cuts(&frames, 128, 1).unwrap().is_empty());

        // 3. `push_audio_stereo_f32` refuses non-stereo `Mp4AudioConfig` when started.
        if ffmpeg_available() {
            let mono_dir = std::env::temp_dir().join(format!(
                "cozy_h3_mono_guard_{}_{}",
                std::process::id(),
                TEST_TMP_COUNTER.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir_all(&mono_dir).unwrap();
            let mut cfg =
                Mp4StreamWriterConfig::new(mono_dir.join("mono.mp4"), 16, 16).with_preset("ultrafast");
            cfg.audio = Some(Mp4AudioConfig {
                sample_rate: H3_AUDIO_SAMPLING_RATE,
                channels: 1,
                bitrate_kbps: 128,
            });
            let mut w = Mp4StreamWriter::start(cfg).unwrap();
            assert!(w.push_audio_stereo_f32(&[0.0; 8], &[0.0; 8]).is_err());
            drop(w);
            let _ = fs::remove_dir_all(&mono_dir);
        }
    }
}
